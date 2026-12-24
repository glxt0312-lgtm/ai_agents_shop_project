from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.config import COURSES_MD_PATH, RULES_MD_PATH

_WORD_RE = re.compile(r"[a-zа-я0-9]+")
_RU_ENDINGS = (
    "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими",
    "иях", "ать", "ять", "ить", "еть", "овать", "ева",
    "ях", "ах", "ей", "ой", "ий", "ый", "ое", "ее", "ую", "юю",
    "ов", "ев", "ам", "ям", "ом", "ем", "ие", "ье", "ия", "ья",
    "ть", "ти", "ет", "ит", "ут", "ют",
    "а", "я", "о", "е", "у", "ю", "ы", "и", "ь",
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # например: "rules.md#Возврат"
    source: str        # имя файла
    title: str         # заголовок раздела ##
    text: str          # полный текст раздела с заголовком


@dataclass(frozen=True)
class SearchResult: 
    chunk: Chunk
    score: float


def _stem_ru(word: str) -> str:
    """Легкий стеммер для русских окончаний, чтобы находить разные падежи."""
    if len(word) < 5:
        return word
    for suffix in _RU_ENDINGS:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize_words(text: str) -> list[str]:
    clean = text.lower().replace("е", "е")
    return [_stem_ru(w) for w in _WORD_RE.findall(clean) if len(w) >= 2]


def tokenize_trigrams(text: str) -> list[str]:
    clean = text.lower().replace("е", "е")
    grams: list[str] = []
    for word in _WORD_RE.findall(clean):
        if len(word) < 3:
            grams.append(word)
        else:
            grams.extend(word[i : i + 3] for i in range(len(word) - 2))
    return grams


def split_markdown_by_h2(path: Path) -> list[Chunk]:
    """Режет Markdown-файл на чанки по заголовкам '## '."""
    raw = path.read_text(encoding="utf-8").strip()
    source = path.name
    chunks: list[Chunk] = []

    current_title = "Общее"
    current_lines: list[str] = []

    for line in raw.splitlines():
        if line.startswith("## "):
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{source}#{current_title}",
                            source=source,
                            title=current_title,
                            text=f"[{source} — {current_title}]\n{body}",
                        )
                    )
            current_title = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}#{current_title}",
                    source=source,
                    title=current_title,
                    text=f"[{source} — {current_title}]\n{body}",
                )
            )

    return chunks


class _BM25Index:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [Counter(tokens) for tokens in docs_tokens]
        self.doc_lens = [len(tokens) for tokens in docs_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.docs)

        df: Counter[str] = Counter()
        for doc in self.docs:
            for term in doc:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        for doc, dl in zip(self.docs, self.doc_lens):
            s = 0.0
            for term in query_tokens:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append(s)
        return scores


class DocumentIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # Повторяем заголовок в индексируемом тексте, чтобы повысить вес совпадения по теме
        indexed_texts = [f"{c.title} {c.title} {c.text}" for c in chunks]
        self._word_index = _BM25Index([tokenize_words(t) for t in indexed_texts])
        self._trigram_index = _BM25Index([tokenize_trigrams(t) for t in indexed_texts])

    @classmethod
    def from_default_files(cls) -> "DocumentIndex":
        chunks = split_markdown_by_h2(RULES_MD_PATH) + split_markdown_by_h2(COURSES_MD_PATH)
        return cls(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        if not query.strip() or not self.chunks:
            return []

        word_scores = self._word_index.score_all(tokenize_words(query))
        tri_scores = self._trigram_index.score_all(tokenize_trigrams(query))

        if mode == "bm25":
            final_scores = word_scores
        elif mode == "trigram":
            final_scores = tri_scores
        else:
            # Нормализуем оба списка в [0, 1] и смешиваем
            w_max = max(word_scores) or 1.0
            t_max = max(tri_scores) or 1.0
            final_scores = [
                0.65 * (w / w_max) + 0.35 * (t / t_max)
                for w, t in zip(word_scores, tri_scores)
            ]

        ranked = sorted(
            (
                SearchResult(chunk=chunk, score=round(score, 4))
                for chunk, score in zip(self.chunks, final_scores)
                if score > 0
            ),
            key=lambda r: r.score,
            reverse=True,
        )
        return ranked[:top_k]