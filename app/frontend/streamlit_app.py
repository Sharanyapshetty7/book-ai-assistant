"""Streamlit interface. It talks to the backend API only.

Start the API first:   uvicorn app.backend.main:app --port 8000
Then:                  streamlit run app/frontend/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.frontend import api_client, helpers

st.set_page_config(page_title="Book AI Assistant", page_icon="📚", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    div[data-testid="stMetric"] {background: #F4F5FA; border-radius: 10px; padding: 8px 14px;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_api():
    return api_client.ApiClient()


api = get_api()
state = st.session_state
state.setdefault("current", None)      # selected document ID
state.setdefault("chats", {})          # document ID -> messages
state.setdefault("summaries", {})      # (document ID, target) -> summary


def call(function, *args, **kwargs):
    """Run an API call; show a friendly error instead of crashing."""
    try:
        return function(*args, **kwargs)
    except (api_client.ApiError, api_client.ApiUnavailable) as error:
        st.error(helpers.friendly_error(error))
        return None


def show_sources(message: dict) -> None:
    cited, other = helpers.split_sources(message.get("sources", []), message["content"])
    for title, group in ((None, cited), ("Other retrieved passages", other)):
        if not group:
            continue
        pages = sorted({s["page"] for s in group})
        label = (f"📖 Sources: page {', '.join(map(str, pages))}" if title is None
                 else f"{title} ({len(group)})")
        with st.expander(label, expanded=False):
            for s in group:
                note = "adjacent context" if s["adjacent"] else (
                    f"similarity {s['similarity']:.2f}" if s["similarity"] is not None
                    else "keyword match")
                shown = f"Page {s['page']}" + (
                    f" (printed {s['page_label']})" if s["page_label"] != str(s["page"]) else "")
                st.markdown(f"**{shown}** · {note}")
                st.text(s["text"])


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("search_query") and message["search_query"] != message.get("question"):
                st.caption(f"Searched for: {message['search_query']}")
            show_sources(message)
            if message.get("steps"):
                st.caption("Path: " + " → ".join(message["steps"]))


# ---- API must be reachable -----------------------------------------------------
try:
    api.health()
except api_client.ApiUnavailable:
    st.title("📚 AI Book Assistant")
    st.error(f"Cannot reach the API at {api.base_url}.")
    st.write("Start it in another terminal, then refresh this page:")
    st.code("uvicorn app.backend.main:app --port 8000", language="bash")
    st.stop()

# ---- sidebar: upload, book list, settings ------------------------------------------
with st.sidebar:
    st.title("📚 Book Assistant")
    if state.get("notice"):
        st.success(state.pop("notice"))

    uploaded = st.file_uploader("Upload a PDF book", type=["pdf"])
    if uploaded and st.button("Process book", type="primary", width="stretch"):
        with st.spinner("Processing... a new book can take a minute."):
            result = call(api.upload, uploaded.name, uploaded.getvalue())
        if result:
            state.current = result["document"]["id"]
            state.notice = helpers.upload_message(result)
            st.rerun()

    documents = call(api.list_documents)
    if documents is None:
        st.stop()
    if not documents:
        st.info("No books yet. Upload a PDF to begin.")
        st.stop()

    ids = [d["id"] for d in documents]
    names = {d["id"]: d["name"] for d in documents}
    index = ids.index(state.current) if state.current in ids else len(ids) - 1
    doc_id = st.selectbox("Your books", ids, index=index, format_func=names.get)
    state.current = doc_id
    document = next(d for d in documents if d["id"] == doc_id)

    with st.popover("🗑 Delete this book", width="stretch"):
        st.write("This removes the book and its search index.")
        if st.button("Yes, delete it"):
            if call(api.delete_document, doc_id) is not False:
                state.chats.pop(doc_id, None)
                state.current = None
                state.notice = "Book deleted."
                st.rerun()

    with st.expander("Retrieval settings"):
        use_agent = st.toggle("Agent mode", value=True,
                              help="Lets Gemini pick a tool. Uses one extra Gemini call.")
        search_type = st.selectbox("Search type", ["mmr", "similarity"])
        top_k = st.slider("Passages to use (top-k)", 1, 10, 6)
        min_similarity = st.slider("Minimum similarity", 0.0, 0.8, 0.25, 0.05)
        page_range = None
        if document["pages"] > 1:
            chosen = st.slider("PDF pages to search", 1, document["pages"],
                               (1, document["pages"]))
            page_range = None if chosen == (1, document["pages"]) else chosen

    if st.button("Clear conversation", width="stretch"):
        state.chats[doc_id] = []

# ---- main page --------------------------------------------------------------------
st.title("📚 AI Book Assistant")
st.caption(f"Reading: **{document['name']}**")
c1, c2, c3 = st.columns(3)
c1.metric("Pages", document["pages"])
c2.metric("Searchable chunks", document["chunks"])
c3.metric("Pages without text", document["skipped_pages"])

view = st.radio("View", ["💬 Chat", "📝 Summaries"], horizontal=True,
                label_visibility="collapsed")

if view == "📝 Summaries":
    chapters = call(api.chapters, doc_id) or []
    modes = ["Whole book"] + (["A chapter"] if chapters else []) + ["A page range"]
    mode = st.radio("What to summarise", modes, horizontal=True)
    args, target = {}, mode
    if mode == "A chapter":
        titles = {c["title"]: c for c in chapters}
        title = st.selectbox("Chapter", list(titles), format_func=lambda t: (
            f"{t} (pages {titles[t]['first_page']}–{titles[t]['last_page']})"))
        args, target = {"chapter": title}, title
    elif mode == "A page range":
        a, b = st.columns(2)
        first = a.number_input("First page", 1, document["pages"], 1)
        last = b.number_input("Last page", 1, document["pages"], min(10, document["pages"]))
        args, target = {"first_page": int(first), "last_page": int(last)}, f"{first}-{last}"
    key = (doc_id, target)
    if st.button("Generate summary", type="primary"):
        with st.spinner("Summarising..."):
            result = call(api.summarize, doc_id, **args)
        if result:
            state.summaries[key] = result["summary"]
    if key in state.summaries:
        st.markdown(state.summaries[key])
        st.caption("Summaries are not fact-checked automatically. Spot-check important details.")
    st.stop()

# ---- chat ----------------------------------------------------------------------------
messages = state.chats.setdefault(doc_id, [])
if not messages:
    st.info("Ask a question about the book below. Follow-up questions work too.")
for message in messages:
    show_message(message)

question = st.chat_input("Ask something about your book...")
if question:
    history = helpers.history_payload(messages)
    messages.append({"role": "user", "content": question})
    show_message(messages[-1])
    with st.chat_message("assistant"):
        with st.spinner("Searching your book..."):
            result = call(api.chat, doc_id, question, history, use_agent=use_agent,
                          search_type=search_type, top_k=top_k,
                          min_similarity=min_similarity, page_range=page_range)
    if result:
        messages.append({"role": "assistant", "content": result["answer"],
                         "sources": result["sources"], "steps": result["steps"],
                         "search_query": result["search_query"], "question": question})
        st.rerun()
    else:
        messages.pop()          # the question was not answered; let the user retry
