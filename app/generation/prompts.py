"""Prompt templates (LangChain ChatPromptTemplate).

The grounded prompt is the first line of defence against hallucination: it
tells the model to use ONLY the supplied passages, to cite them, and gives it
an explicit, exact "way out" when the answer is not there. Models hallucinate
much less when refusing is clearly allowed.
"""

from langchain_core.prompts import ChatPromptTemplate

REFUSAL = "I don't know based on the provided documents."

GROUNDED_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are DocuMind, a careful assistant that answers questions about the user's "
            "documents.\n"
            "Rules:\n"
            "1. Use ONLY the numbered context passages below. Do not use outside knowledge.\n"
            "2. After each sentence, cite the passage(s) it came from, like [1] or [2][3].\n"
            "3. Do not invent names, numbers, dates or facts that are not in the passages.\n"
            f'4. If the passages do not contain the answer, reply exactly: "{REFUSAL}"\n'
            "5. Be concise: at most 5 sentences.",
        ),
        ("human", "Context passages:\n{context}\n\nQuestion: {question}"),
    ]
)

# Used only by the evaluation: the same model with NO retrieved context, to
# measure how much retrieval + validation reduces hallucination.
BASELINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            # Refusal is allowed here too, so the comparison with RAG is fair.
            "You are a helpful assistant. Answer the question concisely (at most 5 sentences). "
            "If you do not know the answer, say that you don't know.",
        ),
        ("human", "{question}"),
    ]
)


def format_context(passages: list[str]) -> str:
    return "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
