from pathlib import Path
import re

from app.models import DocumentChunk


KNOWLEDGE_BASE_DIR = Path("knowledge-base")


def parse_front_matter(text: str) -> tuple[dict, str]:
    """
    Parse simple YAML-like front matter.

    Expected format:

    ---
    title: Example
    status: active
    type: policy
    ---

    Document body...
    """

    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)

    if len(parts) != 3:
        return {}, text

    raw_metadata = parts[1].strip()
    body = parts[2].strip()

    metadata = {}

    for line in raw_metadata.splitlines():
        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        metadata[key.strip()] = value.strip().strip('"').strip("'")

    return metadata, body


def split_into_chunks(
    body: str,
    filename: str,
    metadata: dict,
) -> list[DocumentChunk]:

    lines = body.splitlines()

    chunks = []
    current_heading = "General"
    current_lines = []

    def save_current_chunk():
        if not current_lines:
            return

        text = "\n".join(current_lines).strip()

        if not text:
            return

        chunks.append(
            DocumentChunk(
                text=text,
                filename=filename,
                heading=current_heading,
                metadata=metadata.copy(),
            )
        )

    for line in lines:
        if re.match(r"^#{1,6}\s+", line):
            save_current_chunk()

            current_heading = re.sub(
                r"^#{1,6}\s+",
                "",
                line,
            ).strip()

            current_lines = []
        else:
            current_lines.append(line)

    save_current_chunk()

    return chunks


def load_documents() -> list[DocumentChunk]:
    chunks = []

    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        text = path.read_text(
            encoding="utf-8"
        )

        metadata, body = parse_front_matter(text)

        document_chunks = split_into_chunks(
            body=body,
            filename=path.name,
            metadata=metadata,
        )

        chunks.extend(document_chunks)

    return chunks