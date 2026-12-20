# Demo script (about 3 minutes)

Use a PDF you are allowed to show: your own notes, an open-access paper or textbook, or a
public-domain book. Do not show `.env` or your API key on screen.

## Before recording
1. Start the API and the interface (two terminals) and upload the PDF once so the models are
   loaded. The first upload is slow; do not record it.
2. Free Gemini quota is small. Try the questions once beforehand, then clear the conversation.
3. Close other windows. Use Windows Game Bar (Win + G) or OBS Studio, both free.

## Script
1. **Intro (20 s)**: "This chats with a PDF book. Streamlit talks only to a FastAPI backend;
   retrieval, a LangGraph workflow and a Gemini agent sit behind it."
2. **Upload (20 s)**: upload the book and show the pages and chunks. Upload it again to show
   "already uploaded, nothing added twice".
3. **Question with sources (40 s)**: ask something specific. Open "Sources" and show the pages
   the answer cites. Say: "Cited pages are shown first; the rest are collapsed."
4. **Follow-up (30 s)**: ask a follow-up that uses "it" or "he". Point at "Searched for: ..." to show
   the rewrite.
5. **Summary (30 s)**: open Summaries, pick a chapter, generate. Mention that summaries are not
   fact-checked.
6. **Refusal (15 s)**: ask something not in the book; it should say it cannot find it.
7. **API (20 s)**: open `/docs` and show the endpoints and one response.
8. **Evaluation (20 s)**: show the results table in the README and say what you learned:
   the reranker improved ranking, neighbours improved coverage, smaller chunks did not help.

## If something fails on camera
Stop, check the terminal for the error, and record again. A rate-limit message is normal on
the free tier; wait and retry.
