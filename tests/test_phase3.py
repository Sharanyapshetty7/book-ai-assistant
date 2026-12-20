from app.rag import chains, graph
from app.rag.keyword import bm25_rank
from tests.test_phase1 import book  # noqa: F401  (fixture)
from tests.test_phase2 import ScriptedLLM

GOOD = "deep learning neural networks"
BAD = "zebra volcano submarine"


def run(book, llm, question):
    return graph.ask(book[0], lambda: llm, [], question)


def test_supported_answer(book):
    result = run(book, ScriptedLLM("answer", "SUPPORTED"), GOOD)
    assert result["status"] == "answered"
    assert result["steps"] == ["analyze", "retrieve", "check_relevance",
                               "generate", "check_grounding", "final"]


def test_unsupported_answer_is_replaced(book):
    result = run(book, ScriptedLLM("made up", "UNSUPPORTED"), GOOD)
    assert result["answer"] == graph.UNVERIFIED


def test_failed_check_does_not_show_answer(book):
    result = run(book, ScriptedLLM("answer"), GOOD)     # check call raises
    assert result["status"] == "unverified"


def test_retry_then_success(book):
    result = run(book, ScriptedLLM(GOOD, "answer", "SUPPORTED"), BAD)
    assert result["status"] == "answered" and result["retries"] == 1


def test_retry_is_limited(book):
    llm = ScriptedLLM(BAD)
    result = run(book, llm, BAD)
    assert result["answer"] == chains.NOT_FOUND
    assert result["steps"].count("retrieve") == 2 and len(llm.prompts) == 1


def test_not_found_retries_once_without_grounding(book):
    llm = ScriptedLLM(chains.NOT_FOUND, GOOD, chains.NOT_FOUND)
    result = run(book, llm, GOOD)
    assert result["steps"].count("retrieve") == 2
    assert "check_grounding" not in result["steps"]


def test_keyword_search_ranks_exact_words():
    texts = ["Olive walked home.", "Olive studies pancreatic cancer research.", "Rain."]
    assert bm25_rank("What is Olive's research about?", texts, 3)[0] == 1
