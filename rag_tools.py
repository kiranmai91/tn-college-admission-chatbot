import re
from typing import Any


TOOLS_CATALOG = {
    "resolve_query_tool": "Detect intent and resolve college with confidence and ambiguity metadata.",
    "retrieve_chunks_tool": "Run retrieval with filters and return scored chunks.",
    "synthesize_flow_tool": "Build rule-based step-by-step flow from all college chunks.",
    "build_generation_context_tool": "Assemble normalized model context from chunks + synthesized flow.",
    "format_answer_tool": "Apply intent-specific final output templates and fallback notes.",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _prioritize_clarification_candidates(query: str, ranked: list[dict]) -> list[dict]:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return ranked

    prefix_matches = []
    other_matches = []

    for candidate in ranked:
        normalized_name = _normalize_text(candidate["college_name"])
        if normalized_name.startswith(normalized_query) or normalized_query.startswith(normalized_name):
            prefix_matches.append(candidate)
        else:
            other_matches.append(candidate)

    if len(prefix_matches) >= 2:
        return prefix_matches + other_matches

    return ranked


def _build_clarification_question(query: str, top_two: list[dict]) -> str:
    normalized_query = _normalize_text(query)
    name_one = top_two[0]["college_name"]
    name_two = top_two[1]["college_name"]

    # Human phrasing for the common Anna University ambiguity while keeping retrieval unchanged.
    if "anna university" in normalized_query:
        return (
            "I can help with Anna University Chennai. "
            f"If you meant a regional campus, tell me which one (for example, '{name_one}' or '{name_two}')."
        )

    return (
        "I found multiple college matches for your query. "
        f"Did you mean '{name_one}' or '{name_two}'? "
        "Please pick one so I can give exact steps."
    )


def resolve_query_tool(retriever, query: str, intent_detector) -> dict[str, Any]:
    intent = intent_detector(query)
    college, conf, ranked = retriever.resolve_college_with_confidence(query)

    # Avoid repeatedly prompting for college selection on broad or low-confidence queries.
    needs_clarification = college is None and len(ranked) >= 2 and conf >= 0.56

    clarification_question = ""
    if needs_clarification:
        ranked_for_clarification = _prioritize_clarification_candidates(query, ranked)
        top_two = ranked_for_clarification[:2] if len(ranked_for_clarification) >= 2 else ranked[:2]
        clarification_question = _build_clarification_question(query, top_two)

    return {
        "intent": intent,
        "college_filter": college,
        "college_match_confidence": conf,
        "ranked_candidates": ranked,
        "needs_clarification": needs_clarification,
        "clarification_question": clarification_question,
    }


def retrieve_chunks_tool(retriever, query: str, top_k: int, college_filter: str | None, intent: str):
    return retriever.query(
        user_query=query,
        top_k=top_k,
        college_filter=college_filter,
        chunk_type=intent if intent != "all" else None,
    )


def synthesize_flow_tool(retriever, query: str, intent: str, college_filter: str | None, max_steps: int = 8) -> str:
    return retriever.synthesize_step_by_step_flow(
        query=query,
        intent=intent,
        college_filter=college_filter,
        max_steps=max_steps,
    )


def build_generation_context_tool(chunks: list[dict], synthesized_flow: str) -> str:
    if chunks:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            note = chunk.get("fallback_note", "")
            header = f"[Source {i}: {chunk['college_name']} - {chunk['chunk_type']}]"
            if note:
                header += f"\n! {note}"
            parts.append(f"{header}\n{chunk['text']}")
        context = "\n\n---\n\n".join(parts)
    else:
        context = "No relevant data found."

    if synthesized_flow:
        context = f"{context}\n\n---\n\n{synthesized_flow}"

    return context


def _extract_numbered_lines(text: str) -> list[str]:
    lines = []
    for ln in text.splitlines():
        m = re.match(r"^\s*\d+[.)]\s+(.*)", ln.strip())
        if m:
            lines.append(m.group(1).strip())
    return lines


def _extract_bullet_lines(text: str) -> list[str]:
    lines = []
    for ln in text.splitlines():
        m = re.match(r"^\s*[-*•]\s+(.*)", ln.strip())
        if m:
            lines.append(m.group(1).strip())
    return lines


def _unique_keep_order(items: list[str], max_items: int = 8) -> list[str]:
    seen = set()
    out = []
    for it in items:
        key = it.lower().strip()
        if key and key not in seen:
            out.append(it.strip())
            seen.add(key)
        if len(out) >= max_items:
            break
    return out


def _extract_location_tokens(college_filter: str | None) -> set[str]:
    if not college_filter:
        return set()

    generic = {
        "college", "university", "institute", "technology", "engineering",
        "campus", "school", "of", "and", "the", "for", "science",
        "national", "indian", "state", "autonomous"
    }
    words = re.findall(r"[a-zA-Z]+", college_filter.lower())
    return {w for w in words if len(w) >= 4 and w not in generic}


def format_answer_tool(intent: str, final_answer: str, chunks: list[dict], synthesized_flow: str, college_filter: str | None = None) -> str:
    answer = (final_answer or "").strip()

    inferred_flag = any("fallback_note" in c for c in chunks)
    if not answer:
        answer = "I couldn't find that information right now."

    # Remove stale boilerplate from earlier templates if the model echoes it.
    answer = re.sub(
        r"(?im)^here is a structured answer based on your college information\.?\s*",
        "",
        answer,
    ).strip()
    answer = re.sub(
        r"(?im)^need help with next step\?.*$",
        "",
        answer,
    ).strip()

    if inferred_flag and "inferred" not in answer.lower():
        answer += "\n\nNote: Some details are inferred from admission steps."

    if intent == "documents":
        answer = re.sub(
            r"(?ims)^\*\*?(deadlines|fees|accepted exams / eligibility|accepted exams|eligibility|next step)\*\*?.*$\n?",
            "",
            answer,
        ).strip()

    # Keep final text tidy.
    answer = re.sub(r"\n{3,}", "\n\n", answer).strip()
    return answer
