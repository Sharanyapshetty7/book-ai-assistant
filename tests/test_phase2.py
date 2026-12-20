from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app.rag import chains, graph, memory
from tests.test_phase1 import book  # noqa: F401  (fixture)

CHAT = [{"role": "user", "content": "What is deep learning?"},
        {"role": "assistant", "content": "It uses neural networks."}]


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt.to_messages())
        return AIMessage(content=self.replies.pop(0))


def test_first_question_makes_no_rewrite_call():
    assert memory.condense_question(None, [], "What is AI?") == ("What is AI?", False)


def test_history_is_trimmed():
    history = memory.recent_history([{"role": "user", "content": "x" * 2000}] * 10)
    assert len(history) == 6 and len(history[0].content) == 800


def test_follow_up_uses_rewritten_query_and_history(book):
    llm = ScriptedLLM("deep learning neural networks applications", "answer")
    llm.replies.append("SUPPORTED")
    result = graph.ask(book[0], lambda: llm, CHAT, "What are its applications?")
    assert result["query"] == "deep learning neural networks applications"
    assert result["answer"] == "answer" and result["docs"][0].metadata["page"] == 0
    assert any(m.content == "What is deep learning?" for m in llm.prompts[1])


def test_new_topic_keeps_old_history_out_of_answer(book):
    question = "gradient descent weights loss"
    llm = ScriptedLLM(question, "answer", "SUPPORTED")
    graph.ask(book[0], lambda: llm, CHAT, question)
    assert len(llm.prompts[1]) == 2          # system + current question only


def test_rewrite_failure_falls_back():
    history = memory.recent_history(CHAT)
    assert memory.condense_question(ScriptedLLM(), history, "why?") == ("why?", False)
