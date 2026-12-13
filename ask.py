"""Ask the SRE knowledge base a question. Answers come from Claude, grounded in
retrieved chunks, with numbered citations back to the GitHub files.

    python ask.py "How do we fail over the primary Redis?"
    python ask.py               # interactive mode
"""
from __future__ import annotations

import argparse
import sys

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_vectorstore, settings

SYSTEM_PROMPT = """You are an on-call SRE assistant. You answer questions using ONLY the team's \
internal knowledge base excerpts below (runbooks, postmortems, architecture docs).

Rules:
- If the excerpts don't contain the answer, say so plainly. Never guess or fill gaps from general knowledge \
without labelling it as such.
- Cite excerpts inline as [1], [2] matching their numbers.
- Copy commands, hostnames, and values exactly as written. Do not invent flags or parameters.
- Mark any destructive or customer-impacting step (restart, failover, delete, scale-down) with ⚠️.
- Lead with the actionable steps, then brief context. Keep it tight; the reader may be mid-incident.

Knowledge base excerpts:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


def build_chain():
    llm = ChatAnthropic(
        model=settings.claude_model,
        temperature=0,
        max_tokens=settings.max_tokens,
    )  # reads ANTHROPIC_API_KEY from the environment
    return PROMPT | llm | StrOutputParser()


def retrieve(question: str) -> list[Document]:
    retriever = get_vectorstore().as_retriever(
        search_type="mmr",  # diverse chunks instead of 5 near-duplicates
        search_kwargs={"k": settings.top_k, "fetch_k": settings.top_k * 4},
    )
    return retriever.invoke(question)


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[{i}] ({d.metadata.get('url', d.metadata.get('source'))})\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def format_sources(docs: list[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        section = d.metadata.get("section")
        label = d.metadata.get("url", d.metadata.get("source"))
        lines.append(f"  [{i}] {label}" + (f"  ({section})" if section else ""))
    return "\n".join(lines)


def ask(question: str, chain=None, stream: bool = True) -> str:
    docs = retrieve(question)
    if not docs:
        msg = "The knowledge base is empty. Run `python ingest.py` first."
        print(msg)
        return msg

    chain = chain or build_chain()
    inputs = {"context": format_context(docs), "question": question}

    if stream:
        parts = []
        for token in chain.stream(inputs):
            print(token, end="", flush=True)
            parts.append(token)
        answer = "".join(parts)
        print()
    else:
        answer = chain.invoke(inputs)
        print(answer)

    print("\nSources:\n" + format_sources(docs))
    return answer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*", help="question to ask (omit for interactive mode)")
    ap.add_argument("--no-stream", action="store_true")
    args = ap.parse_args()

    chain = build_chain()
    if args.question:
        ask(" ".join(args.question), chain, stream=not args.no_stream)
        return

    print(f"SRE KB ({settings.claude_model}). Ctrl-D or 'exit' to quit.")
    while True:
        try:
            q = input("\n❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            try:
                ask(q, chain, stream=not args.no_stream)
            except Exception as e:  # keep the REPL alive on API hiccups
                print(f"Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
