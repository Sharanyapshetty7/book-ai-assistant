"""CLI: python main.py path/to/book.pdf"""
import sys
from pathlib import Path

from app.rag import chains, embeddings, graph, ingest


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python main.py path/to/book.pdf")
    path = Path(sys.argv[1])
    store, info = ingest.ingest_pdf(path.read_bytes(), path.name, embeddings.get_embeddings())
    llm = chains.get_llm()
    print(f"Ready: {info}. Press 0 to exit.")
    messages = []
    while (query := input("You: ").strip()) != "0":
        if query:
            answer = graph.ask(store, lambda: llm, messages, query)["answer"]
            print("\nAI:", answer, "\n")
            messages += [{"role": "user", "content": query},
                         {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
