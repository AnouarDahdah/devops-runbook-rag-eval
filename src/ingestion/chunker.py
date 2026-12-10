from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Any, List, Tuple


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]


def _fallback_parse_frontmatter(raw_yaml: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for line in raw_yaml.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


def parse_frontmatter(markdown_text: str) -> Tuple[Dict[str, Any], str]:
    """
    Extracts YAML frontmatter enclosed in leading `---` fences using PyYAML when
    available, falling back to a lightweight line parser otherwise.
    """
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", markdown_text, flags=re.DOTALL)
    if not match:
        return {}, markdown_text

    raw_yaml, body = match.group(1), match.group(2)
    try:
        import yaml

        parsed = yaml.safe_load(raw_yaml)
        if isinstance(parsed, dict):
            return parsed, body
        return {}, body
    except ImportError:
        return _fallback_parse_frontmatter(raw_yaml), body
    except Exception:
        return _fallback_parse_frontmatter(raw_yaml), body


def chunk_markdown_document(
    file_path: Path,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> List[Chunk]:
    raw_text = file_path.read_text(encoding="utf-8-sig")
    frontmatter, body = parse_frontmatter(raw_text)

    base_meta: Dict[str, Any] = {
        "doc_id": frontmatter.get("doc_id", file_path.stem),
        "service": frontmatter.get("service", "general"),
        "severity": frontmatter.get("severity", "medium"),
        "owner": frontmatter.get("owner", "platform-team"),
        "source_file": file_path.name,
    }
    for k, v in frontmatter.items():
        if k not in base_meta:
            base_meta[k] = v

    sections = re.split(r"(?m)^##\s+", body.strip())
    chunks: List[Chunk] = []
    idx = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].strip() if lines else "overview"
        content = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
        if not content:
            content = heading

        step = max(1, max_chars - overlap_chars)
        start = 0
        while start < len(content):
            piece = content[start : start + max_chars].strip()
            if piece:
                chunk_meta = dict(base_meta)
                chunk_meta["section"] = heading
                chunk_id = f"{base_meta['doc_id']}::c{idx:02d}"
                chunks.append(Chunk(chunk_id=chunk_id, text=piece, metadata=chunk_meta))
                idx += 1
            start += step

    return chunks


def load_runbooks_from_dir(
    docs_dir: Path,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> List[Chunk]:
    if not docs_dir.exists():
        return []
    all_chunks: List[Chunk] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        all_chunks.extend(
            chunk_markdown_document(md_file, max_chars=max_chars, overlap_chars=overlap_chars)
        )
    return all_chunks

