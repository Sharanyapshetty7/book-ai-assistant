"""Conversation memory: recent history and follow-up question rewriting."""
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app import config
from app.rag.chains import response_text

logger = logging.getLogger(__name__)

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the latest question as a standalone search query for a book.\n"
     "Use the chat history only to resolve references such as 'it', 'its', "
     "'they' or 'explain that more'.\n"
     "If the latest question is already clear or starts a new topic, return it "
     "exactly as written.\n"
     "Do not answer it. Return only the question."),
    MessagesPlaceholder("history"),
    ("human", "Latest question: {question}"),
])


def recent_history(messages: list[dict]) -> list:
    """Turn stored chat messages into a short list of LangChain messages."""
    types = {"user": HumanMessage, "assistant": AIMessage}
    return [
        types[m["role"]](content=m["content"][:config.HISTORY_CHARS])
        for m in messages[-config.HISTORY_MESSAGES:]
    ]


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def condense_question(llm, history: list, question: str) -> tuple[str, bool]:
    """Return (search query, depends_on_history)."""
    if not history:
        return question, False              # first question: no LLM call
    try:
        prompt = REWRITE_PROMPT.invoke({"history": history, "question": question})
        rewritten = response_text(llm.invoke(prompt)).strip().strip('"')
    except Exception:
        logger.exception("Rewrite failed, using the original question")
        return question, False
    if not rewritten or _normalise(rewritten) == _normalise(question):
        return question, False
    return rewritten, True
