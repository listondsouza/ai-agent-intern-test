from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    text: str
    filename: str
    heading: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float