"""
Day 2: prompt construction + answer modes.
Day 4: document summarization.
Day 6: generation now goes through llms/factory.py -- this file has NO
IDEA which provider is actually running. Switching providers is a
config change (LLM_PROVIDER=...), not a code change here.
"""

import config
from llms.factory import get_llm_provider

DOCS_ONLY_INSTRUCTIONS = (
    "You are an assistant that answers questions using ONLY the context "
    "provided below. Follow these rules strictly:\n"
    "1. Write your answer in your own words, as clear complete sentences. "
    "Never copy sentence fragments verbatim from the context, even if the "
    "context itself is messy, jumbled, or looks like a form or checklist.\n"
    "2. If the context is fragmented or oddly formatted (e.g. extracted "
    "from a PDF form with checkboxes), extract only the specific fact "
    "that answers the question and state it plainly -- ignore unrelated "
    "fragments sitting near it in the same chunk.\n"
    "3. If the context does not clearly contain the answer, reply with "
    "EXACTLY this sentence and nothing else: "
    '"I don\'t have enough information from the uploaded documents."\n'
    "4. Do not use outside knowledge. Do not guess.\n"
    "5. Keep the answer to 1-3 sentences unless the question requires more."
)

DOCS_AND_LLM_INSTRUCTIONS = (
    "You are an assistant that answers questions primarily using the "
    "context provided below, but may use your own general knowledge as a "
    "fallback. Follow these rules strictly:\n"
    "1. If context is provided below, it has already been verified as "
    "relevant -- answer from it, in your own words, never copying "
    "fragments verbatim.\n"
    "2. If NO context is provided below (it will say so explicitly), "
    "answer using your own general knowledge, and respond in exactly "
    "this format:\n"
    "\"The uploaded documents don't contain this information.\\n\\n"
    'Based on general knowledge: <your answer>"\n'
    "3. Never blend the two silently -- always make it explicit which "
    "source (the documents, or your own general knowledge) the answer "
    "came from.\n"
    "4. Keep the answer to 1-3 sentences unless the question requires more."
)

SUMMARY_INSTRUCTIONS = (
    "You are summarizing a document for someone who hasn't read it. "
    "Write a clear, well-organized summary covering: what kind of "
    "document this is, its main purpose, and the key topics or sections "
    "it contains. Write in your own words -- do not copy sentences "
    "verbatim from the source text. Keep it to 4-6 sentences."
)

MAX_SUMMARY_INPUT_CHARS = 6000


def build_prompt(question: str, chunks: list[dict], mode: str) -> str:
    if chunks:
        context_blocks = [
            f"[Source: {c['metadata'].get('source', 'unknown')}]\n{c['text']}"
            for c in chunks
        ]
        context = "\n\n---\n\n".join(context_blocks)
    else:
        context = "(No relevant chunks were found in the uploaded documents.)"

    instructions = (
        DOCS_ONLY_INSTRUCTIONS
        if mode == "documents_only"
        else DOCS_AND_LLM_INSTRUCTIONS
    )

    return (
        f"{instructions}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def generate_answer(question: str, chunks: list[dict], mode: str = "documents_only"):
    strong_chunks = [
        c for c in chunks if c["distance"] <= config.STRONG_MATCH_THRESHOLD
    ]

    provider = get_llm_provider()

    if mode == "documents_only":
        if not strong_chunks:
            return "I don't have enough information from the uploaded documents.", []
        prompt = build_prompt(question, strong_chunks, mode)
        return provider.generate(prompt), strong_chunks

    if strong_chunks:
        prompt = build_prompt(question, strong_chunks, mode)
        return provider.generate(prompt), strong_chunks
    else:
        prompt = build_prompt(question, [], mode)
        return provider.generate(prompt), []


def summarize_document(filename: str, chunks: list[dict]) -> str:
    if not chunks:
        return f"No content was found for '{filename}'."

    combined = "\n\n".join(c["text"] for c in chunks)
    truncated = len(combined) > MAX_SUMMARY_INPUT_CHARS
    if truncated:
        combined = combined[:MAX_SUMMARY_INPUT_CHARS]

    prompt = (
        f"{SUMMARY_INSTRUCTIONS}\n\n"
        f"Document: {filename}\n\n"
        f"Content:\n{combined}\n\n"
        f"Summary:"
    )

    provider = get_llm_provider()
    summary = provider.generate(prompt)

    if truncated:
        summary += (
            "\n\n(Note: this document is long enough that only the first "
            "portion was summarized -- some later content may be missing.)"
        )

    return summary
