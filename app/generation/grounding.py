"""Post-generation grounding validation - the last line of defence.

Even with a strict prompt, LLMs sometimes add facts that are not in the
context. Before an answer is served we check it sentence by sentence:

  1. Split the answer into sentences and drop citation markers like [2].
  2. Embed each sentence and compare (cosine) with every retrieved passage,
     every sentence, every line and every clause (split at ; , |) of them.
     Sentence-level comparison catches paraphrases that a whole-passage
     comparison would dilute; lines and clauses do the same for list-style
     documents (resumes, slides, spec sheets) that have almost no full stops.
  3. A sentence is SUPPORTED only if ALL of these hold:
       a) its best similarity >= support_threshold                (topic check)
       b) every number it mentions also appears in the sources    (number check)
       c) every capitalised name in it (people, companies, places
          - "named entities") also appears in the sources         (entity check)
     Why b) and c)? Embeddings measure *topic*, not *truth*: "TrolleyX was
     designed by Elon Musk" is on-topic for a TrolleyX manual, and "2019" vs
     "2021" look almost identical to an embedding. Invented numbers and names
     are the most common hallucinations, so we check them exactly.
  4. grounding score = supported sentences / checked sentences.
     If the score < min_grounding_score the answer is rejected.

This is a heuristic (an NLI model would be stricter), but it is cheap - it
reuses the embedding model already loaded - and it measurably filters out
answers the model made up.
"""

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
from langchain_core.embeddings import Embeddings

from app.generation.prompts import REFUSAL

CITATION = re.compile(r"\[\d+\]")
# gpt-oss sometimes cites as 【1】 or 【1†L3-L5】 (CJK lenticular brackets) instead of [1].
FANCY_CITATION = re.compile(r"【(\d+)[^】]*】")
NON_BREAKING_HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


def normalize_llm_text(text: str) -> str:
    """Clean LLM output before anything else looks at it.

    Real models use typographic Unicode that breaks naive string matching:
      * U+202F narrow no-break space in "180\\u202fkg"  -> NFKC folds it to " "
      * U+2011 non-breaking hyphen in "3691\\u20114"     -> "-"
      * 【1】 citations                                   -> [1]
    NFKC = Unicode "Normalization Form KC" (compatibility composition): it maps
    look-alike "compatibility" characters to their plain equivalents.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(NON_BREAKING_HYPHENS)
    text = FANCY_CITATION.sub(r"[\1]", text)
    return text.strip()


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class GroundingResult:
    score: float
    is_grounded: bool
    unsupported_sentences: list[str] = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    text = CITATION.sub("", text)
    sentences = [" ".join(s.split()) for s in SENTENCE_SPLIT.split(text)]
    return [s for s in sentences if s]


def passage_sentences(passage: str) -> list[str]:
    """Sentences of a SOURCE passage, robust to hard line-wraps.

    PDFs and plain-text files often wrap lines in the middle of a sentence, so
    a line break is not a sentence boundary. We split into paragraphs at blank
    lines, drop Markdown heading lines ("## Leave policy"), re-join wrapped
    lines with spaces, and only then split at . ! ?
    """
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", passage):
        lines = [ln for ln in paragraph.splitlines() if not ln.lstrip().startswith("#")]
        text = " ".join(" ".join(lines).split())
        sentences.extend(s for s in re.split(r"(?<=[.!?])\s+", text) if s)
    return sentences


BULLET = "•◦▪‣·*-–—> \t"


def passage_lines(passage: str) -> list[str]:
    """Individual lines of a SOURCE passage, bullet markers stripped.

    Resumes and slide decks are lists, not prose: "Languages: Python, C++, SQL"
    has no full stop, so passage_sentences() returns the whole 700-character
    chunk as one "sentence" and a correct short answer is compared with a
    diluted mix of skills, dates and awards (measured: cosine 0.48 < 0.55).
    One line = one fact in such documents (measured: 0.73 for the same answer).
    """
    lines = (ln.strip(BULLET) for ln in passage.splitlines() if not ln.lstrip().startswith("#"))
    return [" ".join(ln.split()) for ln in lines if ln]


CLAUSE_SPLIT = re.compile(r"[;|,]")


def line_clauses(lines: list[str]) -> list[str]:
    """Clauses of each line: one resume line often packs several facts.

    "M.Tech + B.Tech - Computer Science; CGPA: 7.91 2022 - 2027" -> the answer
    "The CGPA is 7.91." scores 0.49 against the whole line but 0.79 against the
    clause "CGPA: 7.91 2022 - 2027" (measured). Used IN ADDITION to whole lines,
    because splitting "Languages: Python, C++, SQL" at commas would lose its meaning.
    """
    return [c.strip() for line in lines for c in CLAUSE_SPLIT.split(line) if c.strip()]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def _entities(sentence: str) -> set[str]:
    """Capitalised words that are NOT the first word of the sentence.

    A cheap stand-in for NER (Named Entity Recognition): mid-sentence capitals
    are almost always names - "Elon", "Tesla", "Pune". The first word is
    skipped because every sentence starts with a capital letter.
    """
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", sentence)
    return {w.lower() for w in words[1:] if w[0].isupper() and w != "I"}


def is_refusal(answer: str) -> bool:
    return REFUSAL.lower().rstrip(".") in answer.lower()


class GroundingValidator:
    def __init__(
        self, embeddings: Embeddings, support_threshold: float = 0.55, min_grounding_score: float = 0.6
    ):
        self._embeddings = embeddings
        self.support_threshold = support_threshold
        self.min_grounding_score = min_grounding_score

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)

    def validate(self, answer: str, passages: list[str]) -> GroundingResult:
        # Very short fragments ("Yes.") carry no checkable claim - skip them.
        sentences = [s for s in split_sentences(answer) if len(s.split()) >= 3]
        if not sentences or is_refusal(answer):
            return GroundingResult(score=1.0, is_grounded=True)
        if not passages:
            return GroundingResult(score=0.0, is_grounded=False, unsupported_sentences=sentences)

        evidence = list(passages)
        for passage in passages:
            lines = passage_lines(passage)
            units = passage_sentences(passage) + lines + line_clauses(lines)
            evidence.extend(dict.fromkeys(u for u in units if len(u.split()) >= 3))  # dedupe, keep order

        ans_vecs = self._normalize(np.asarray(self._embeddings.embed_documents(sentences), "float32"))
        ev_vecs = self._normalize(np.asarray(self._embeddings.embed_documents(evidence), "float32"))
        best_sim = (ans_vecs @ ev_vecs.T).max(axis=1)  # best matching evidence per sentence

        source_text = " ".join(passages)
        source_numbers = _numbers(source_text)
        source_words = set(re.findall(r"[a-z0-9\-]+", source_text.lower()))
        unsupported = [
            sentence
            for sentence, sim in zip(sentences, best_sim, strict=True)
            if sim < self.support_threshold  # a) off-topic
            or not _numbers(sentence) <= source_numbers  # b) invented number
            or not _entities(sentence) <= source_words  # c) invented name
        ]
        score = 1 - len(unsupported) / len(sentences)
        return GroundingResult(
            score=round(float(score), 3),
            is_grounded=score >= self.min_grounding_score,
            unsupported_sentences=unsupported,
        )
