from typing import Dict, List, Any


PROMPTS: Dict[str, str] = {
    "v1_concise": (
        "You are a DevOps assistant. Use the runbook excerpts below to answer the incident question.\n\n"
        "Runbook excerpts:\n{context}\n\n"
        "Question: {question}\n"
        "Answer concisely:"
    ),
    "v2_grounded_strict": (
        "You are an on-call SRE/DevOps assistant for IT runbooks.\n"
        "Rules:\n"
        "1. Rely strictly on the provided runbook excerpts.\n"
        "2. Cite the runbook doc_id and section for every claim.\n"
        "3. If the excerpts do not contain enough information, state what is missing rather than guessing.\n"
        "4. Present triage and resolution steps clearly.\n\n"
        "Runbook excerpts:\n{context}\n\n"
        "Incident Question: {question}\n"
        "Response:"
    ),
}


def format_context(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return "[No matching runbook excerpts retrieved]"
    blocks: List[str] = []
    for i, h in enumerate(hits, start=1):
        meta_str = (
            f"chunk_id={h.get('chunk_id')} | service={h.get('service')} | "
            f"severity={h.get('severity')} | section={h.get('section')} | score={h.get('score', 0.0):.3f}"
        )
        blocks.append(f"[{i}] ({meta_str})\n{h.get('text', '').strip()}")
    return "\n\n".join(blocks)


def build_prompt(prompt_version: str, question: str, hits: List[Dict[str, Any]]) -> str:
    if prompt_version not in PROMPTS:
        raise ValueError(f"Unknown prompt_version '{prompt_version}'. Available: {list(PROMPTS.keys())}")
    context = format_context(hits)
    return PROMPTS[prompt_version].format(context=context, question=question)
