from dataclasses import dataclass, asdict
from pathlib import Path
import re
from typing import List, Dict, Any


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_markdown_with_frontmatter(raw_text: str) -> tuple[Dict[str, str], str]:
    """Extract simple key: value frontmatter if delimited by '---' at the top."""
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").lstrip()
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", normalized, flags=re.DOTALL)
    if not match:
        return {}, normalized.strip()

    meta: Dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip().strip('"').strip("'")
    return meta, match.group(2).strip()


def chunk_runbook(
    file_path: Path,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> List[Chunk]:
    """
    Split a runbook by markdown sections ('## ') first so operational steps stay together,
    then split oversized sections with character overlap.
    """
    raw_text = file_path.read_text(encoding="utf-8")
    doc_meta, body = parse_markdown_with_frontmatter(raw_text)
    doc_id = doc_meta.get("doc_id", file_path.stem)

    sections = re.split(r"(?m)^(?=##\s+)", body)
    chunks: List[Chunk] = []
    idx = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue

        heading_match = re.match(r"^##\s+(.+)$", sec.splitlines()[0])
        section_name = heading_match.group(1).strip() if heading_match else "overview"

        if len(sec) <= max_chars:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-c{idx}",
                    text=sec,
                    metadata={
                        **doc_meta,
                        "source_file": file_path.name,
                        "section": section_name,
                        "char_start": 0,
                    },
                )
            )
            idx += 1
        else:
            step = max(1, max_chars - overlap_chars)
            for start in range(0, len(sec), step):
                part = sec[start : start + max_chars].strip()
                if not part:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}-c{idx}",
                        text=part,
                        metadata={
                            **doc_meta,
                            "source_file": file_path.name,
                            "section": section_name,
                            "char_start": start,
                        },
                    )
                )
                idx += 1
                if start + max_chars >= len(sec):
                    break

    return chunks


def load_runbooks_from_dir(docs_dir: Path) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        all_chunks.extend(chunk_runbook(md_file))
    return all_chunks
