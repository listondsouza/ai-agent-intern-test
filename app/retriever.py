from dataclasses import dataclass

from app.loader import load_documents
from app.models import DocumentChunk


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float


class Retriever:

    def __init__(self):
        self.chunks = load_documents()

    def _tokenize(self, text: str) -> set[str]:
        return {
            word.lower().strip(".,!?():;\"'")
            for word in text.split()
            if word.strip()
        }

    def _score(self, query: str, chunk: DocumentChunk) -> float:
        query_tokens = self._tokenize(query)

        text_tokens = self._tokenize(
            chunk.text
            + " "
            + chunk.heading
            + " "
            + chunk.filename
        )

        overlap = len(query_tokens & text_tokens)

        score = float(overlap)

        metadata = chunk.metadata

        # Strong preference for customer-facing active material.
        if metadata.get("status") == "active":
            score += 4

        if metadata.get("audience") == "customer":
            score += 4

        if metadata.get("policy_authority") == "official":
            score += 3

        # Never prefer superseded content.
        if metadata.get("status") == "superseded":
            score -= 20

        # Draft/internal/non-authoritative content should not
        # normally answer customer questions.
        if metadata.get("audience") == "internal":
            score -= 15

        if metadata.get("policy_authority") == "none":
            score -= 15

        if metadata.get("customer_answering") == "false":
            score -= 20

        # Intent-specific boosts.
        query_lower = query.lower()

        if "trailplus" in query_lower:
            if "trailplus" in (
                chunk.text + chunk.heading
            ).lower():
                score += 10

        if "canada" in query_lower:
            if "canada" in (
                chunk.text + chunk.heading
            ).lower():
                score += 10

        if "international" in query_lower:
            if "international" in (
                chunk.text + chunk.heading
            ).lower():
                score += 10

        if "breeze" in query_lower:
            if "breeze" in (
                chunk.text + chunk.heading
            ).lower():
                score += 10

        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        audience: str = "customer",
    ) -> list[SearchResult]:

        scored = []

        for chunk in self.chunks:

            if audience == "customer":

                # Completely exclude content that is explicitly
                # marked as non-customer-answering.
                if chunk.metadata.get(
                    "customer_answering"
                ) == "false":
                    continue

                # Do not retrieve internal-only documents for
                # customer answers.
                if chunk.metadata.get(
                    "audience"
                ) == "internal":
                    continue

            score = self._score(query, chunk)

            if score > 0:
                scored.append(
                    SearchResult(
                        chunk=chunk,
                        score=score,
                    )
                )

        scored.sort(
            key=lambda result: (
                result.score,
                result.chunk.metadata.get(
                    "effective_date",
                    "",
                ),
            ),
            reverse=True,
        )

        return scored[:top_k]