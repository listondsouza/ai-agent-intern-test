from pathlib import Path
import re

from app.models import DocumentChunk


KNOWLEDGE_BASE_DIR = Path("knowledge-base")


def parse_front_matter(text: str) -> tuple[dict, str]:
    """
    Parse simple YAML-like front matter.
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

        metadata[key.strip()] = (
            value.strip()
            .strip('"')
            .strip("'")
        )

    return metadata, body


def _heading_level(line: str) -> int | None:
    match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)

    if not match:
        return None

    return len(match.group(1))


def _heading_text(line: str) -> str:
    return re.sub(
        r"^#{1,6}\s+",
        "",
        line,
    ).strip()


def split_into_chunks(
    body: str,
    filename: str,
    metadata: dict,
) -> list[DocumentChunk]:

    lines = body.splitlines()

    sections = []

    current_heading = "General"
    current_level = 0
    current_lines = []

    def save_section():
        text = "\n".join(current_lines).strip()

        if not text:
            return

        sections.append(
            {
                "heading": current_heading,
                "level": current_level,
                "text": text,
            }
        )

    for line in lines:
        level = _heading_level(line)

        if level is not None:
            save_section()

            current_heading = _heading_text(line)
            current_level = level
            current_lines = []

        else:
            current_lines.append(line)

    save_section()

    chunks = []

    for index, section in enumerate(sections):

        section_metadata = metadata.copy()

        section_metadata["section_index"] = index
        section_metadata["section_count"] = len(sections)

        # Preserve the document identity.
        section_metadata["source_document"] = filename

        # Add nearby context, but do not blindly merge the whole
        # document. This helps answer questions requiring related
        # sections without making every chunk enormous.
        context_parts = []

        if index > 0:
            previous = sections[index - 1]

            context_parts.append(
                (
                    "PREVIOUS_SECTION_HEADING: "
                    + previous["heading"]
                )
            )

            context_parts.append(
                (
                    "PREVIOUS_SECTION_CONTENT:\n"
                    + previous["text"]
                )
            )

        if index + 1 < len(sections):
            following = sections[index + 1]

            context_parts.append(
                (
                    "NEXT_SECTION_HEADING: "
                    + following["heading"]
                )
            )

            context_parts.append(
                (
                    "NEXT_SECTION_CONTENT:\n"
                    + following["text"]
                )
            )

        if context_parts:
            searchable_text = (
                section["text"]
                + "\n\n"
                + "\n\n".join(context_parts)
            )
        else:
            searchable_text = section["text"]

        chunks.append(
            DocumentChunk(
                text=searchable_text,
                filename=filename,
                heading=section["heading"],
                metadata=section_metadata,
            )
        )

    return chunks


def load_documents() -> list[DocumentChunk]:

    chunks = []

    if not KNOWLEDGE_BASE_DIR.exists():
        return chunks

    for path in sorted(
        KNOWLEDGE_BASE_DIR.glob("*.md")
    ):
        try:
            text = path.read_text(
                encoding="utf-8"
            )
        except OSError:
            continue

        metadata, body = parse_front_matter(text)

        document_chunks = split_into_chunks(
            body=body,
            filename=path.name,
            metadata=metadata,
        )

        chunks.extend(document_chunks)

    return chunks