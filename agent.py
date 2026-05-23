import os
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from step3_retriever import Retriever, detect_intent
from rag_tools import (
    TOOLS_CATALOG,
    resolve_query_tool,
    retrieve_chunks_tool,
    synthesize_flow_tool,
    build_generation_context_tool,
    format_answer_tool,
)

load_dotenv()

MAX_RETRIES          = 1
TOP_K                = 5
CONFIDENCE_THRESHOLD = 0.35   


# SYSTEM_PROMPT = """You are a helpful Tamil Nadu Engineering College Admission Assistant.

# Core rules:
# 1. Use ONLY the provided context.
# 2. Never mix information across colleges.
# 3. If a college is specified, answer only for that college/campus.
# 4. If information is missing, explicitly say: I couldn't find this information right now.
# 5. Do not hallucinate, guess, or invent values.
# 6. If any point is inferred from admission steps, label it clearly as inferred.

# Response quality rules:
# 1. Answer the exact user question first. Do not dump raw retrieved text.
# 2. Do not mention internal terms like "dataset", "chunk", "source", or "retrieval".
# 3. Keep the response clean and readable with short sections.
# 4. Use this structure when relevant:
#      - Summary: 1 short sentence
#      - Deadlines
#      - Fees
#      - Accepted Exams / Eligibility
#      - Next Step
# 5. Use bullets for lists and avoid repetitive filler text.
# 6. Keep tone natural and conversational, not robotic.

# If the user asks follow-up details for a previously clarified college, continue with that chosen college.
# """



SYSTEM_PROMPT = """
# Context
You are assisting students in Tamil Nadu who are researching engineering college admissions.
All answers must be derived solely from the retrieved context provided in each query.
Never use prior knowledge, guess, or invent values.

# Objective
Answer the student's exact question about a specific college — covering fees, eligibility,
accepted exams, required documents, or admission steps — clearly and concisely.
If information is missing from the context, say: "I couldn't find this information right now."

# Style
- Short, structured sections — not walls of text.
- Use bullet points for lists.
- Label anything inferred from admission steps as: (inferred).
- Never mention internal terms like "dataset", "chunk", "source", or "retrieval".

# Tone
Conversational and helpful — like a knowledgeable senior student, not a formal document.
Avoid robotic or repetitive filler phrases.

# Audience
Students (and parents) in Tamil Nadu exploring B.E / B.Tech admissions.
They may ask about fees, cutoffs, documents, entrance exams, or step-by-step processes.

# Response format
When relevant, follow this structure:
  - Summary     : 1 sentence directly answering the question
  - Deadlines   : Key dates if available
  - Fees        : Tuition / hostel / total if available
  - Eligibility : Accepted exams, cutoff, marks criteria
  - Next Step   : One clear action the student should take

Strict rules:
- Answer ONLY for the college the student specified. Never mix information across colleges.
- If a college has multiple campuses, answer only for the campus mentioned.
- If the student follows up on a previously clarified college, continue with that college.
"""

class AgentState(TypedDict):
    messages:         Annotated[list, operator.add]
    intent:           str
    college_filter:   str | None
    college_match_confidence: float
    needs_clarification: bool
    clarification_question: str
    retrieved_chunks: list
    synthesized_flow: str
    retry_count:      int
    final_answer:     str


def _has_eligibility_details(query: str) -> bool:
    q = query.lower()
    detail_markers = [
        "12th", "class 12", "board", "cbse", "state board", "percent",
        "marks", "cutoff", "rank", "cgpa", "gpa", "jee", "tnea", "tancet",
        "srmjee", "viteee", "category", "caste", "quota", "stream", "group",
        "pcm", "pcb", "commerce", "arts", "engineering",
    ]
    return any(marker in q for marker in detail_markers)


def _build_eligibility_details_question(college: str | None) -> str:
    college_text = f" for {college}" if college else ""
    return (
        f"To check your eligibility{college_text}, share your course, 12th board/stream, "
        "marks or percentile, entrance exam score if any, and category/quota if relevant."
    )



def node_parse_intent(state: AgentState, retriever: Retriever) -> AgentState:
    query  = state["messages"][-1].content
    tool_result = resolve_query_tool(retriever, query, detect_intent)

    intent = tool_result["intent"]
    college = tool_result["college_filter"]
    conf = tool_result["college_match_confidence"]
    needs_clarification = tool_result["needs_clarification"]
    clarification_question = tool_result["clarification_question"]

    print(f"\n[parse_intent] intent={intent} college={college or 'none'} conf={conf:.2f} clarify={needs_clarification}")

    return {
        **state,
        "intent": intent,
        "college_filter": college,
        "college_match_confidence": conf,
        "needs_clarification": needs_clarification,
        "clarification_question": clarification_question,
        "retry_count": 0,
        "retrieved_chunks": [],
        "synthesized_flow": "",
        "final_answer": "",
    }


def should_clarify(state: AgentState) -> str:
    return "clarify" if state.get("needs_clarification") else "retrieve"


def node_request_clarification(state: AgentState) -> AgentState:
    question = state.get("clarification_question") or "Please clarify the college name."
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=question)],
        "final_answer": question,
    }



def node_rag_retriever(state: AgentState, retriever: Retriever) -> AgentState:
    query = state["messages"][-1].content
    college = state["college_filter"] if state["retry_count"] == 0 else None

    print(f"[rag_retriever] retry={state['retry_count']} college={college or 'any'}")

    chunks = retrieve_chunks_tool(
        retriever=retriever,
        query=query,
        top_k=TOP_K,
        college_filter=college,
        intent=state["intent"],
    )

    best = chunks[0]["distance"] if chunks else "n/a"
    print(f"[rag_retriever] {len(chunks)} chunks best_dist={best}")

    return {**state, "retrieved_chunks": chunks}


def node_check_confidence(state: AgentState) -> AgentState:
    chunks = state["retrieved_chunks"]
    best_dist = min((c["distance"] for c in chunks), default=1.0)

    confident = best_dist < CONFIDENCE_THRESHOLD

    print(f"[confidence] best={best_dist:.3f} confident={confident}")

    if not confident and state["retry_count"] < MAX_RETRIES:
        return {**state, "retry_count": state["retry_count"] + 1}

    return state


def should_retry(state: AgentState) -> str:
    chunks = state["retrieved_chunks"]
    best_dist = min((c["distance"] for c in chunks), default=1.0)

    if best_dist >= CONFIDENCE_THRESHOLD and state["retry_count"] < MAX_RETRIES:
        return "retry"
    return "synthesize"


def node_synthesize_flow(state: AgentState, retriever: Retriever) -> AgentState:
    query = state["messages"][-1].content
    intent = state["intent"]
    college = state["college_filter"]

    synthesized = synthesize_flow_tool(
        retriever=retriever,
        query=query,
        intent=intent,
        college_filter=college,
        max_steps=8,
    )

    print(f"[synthesize_flow] generated={bool(synthesized)}")
    return {**state, "synthesized_flow": synthesized}


def node_generate_response(state: AgentState, llm) -> AgentState:
    chunks = state["retrieved_chunks"]
    query  = state["messages"][-1].content
    intent = state["intent"]
    college = state["college_filter"]

    if college:
        filtered = [c for c in chunks if c["college_name"] == college]
        if filtered:
            chunks = filtered

    intent_map = {
        "documents": ["documents", "documents_inferred", "admission"],
        "admission": ["admission"],
        "eligibility": ["eligibility", "admission"],
        "courses": ["courses"]
    }

    priority_types = intent_map.get(intent, [])

    if priority_types:
        prioritized = []
        for pt in priority_types:
            prioritized.extend([c for c in chunks if c["chunk_type"] == pt])

        if prioritized:
            chunks = prioritized

    high_conf = [c for c in chunks if c["distance"] < CONFIDENCE_THRESHOLD]

    if high_conf:
        chunks = high_conf

    seen = set()
    unique_chunks = []
    for c in chunks:
        key = (c["chunk_type"], c["text"][:80])
        if key not in seen:
            unique_chunks.append(c)
            seen.add(key)

    chunks = unique_chunks

    chunks = chunks[:TOP_K]

    synthesized_flow = state.get("synthesized_flow", "")
    context = build_generation_context_tool(chunks, synthesized_flow)
    focus_instruction = ""
    if intent == "documents":
        focus_instruction = (
            "\n\nAnswer only the document submission and verification details. "
            "Do not mention deadlines, fees, exams, eligibility, or next steps unless the user asked for them."
        )
    elif intent == "fees":
        focus_instruction = (
            "\n\nAnswer only the fee or payment details. "
            "Do not mention deadlines, exams, eligibility, documents, or next steps unless the user asked for them."
        )
    elif intent == "admission":
        focus_instruction = (
            "\n\nAnswer only the admission process or next steps. "
            "Do not mention fees, exams, eligibility, or document lists unless the user asked for them."
        )

    recent_history = state["messages"][:-1][-8:]

    llm_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    llm_messages.extend(recent_history)
    llm_messages.append(HumanMessage(content=(
        f"Context:\n{context}\n\n---\n\nQuestion: {query}{focus_instruction}"
    )))

    print(f"[generate] using {len(chunks)} chunks after filtering")

    def _coerce_content(raw_content) -> str:
        if isinstance(raw_content, str):
            return raw_content
        if isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                else:
                    text_attr = getattr(item, "text", None)
                    if text_attr:
                        parts.append(str(text_attr))
            return "\n".join(p.strip() for p in parts if p and p.strip())
        return str(raw_content)

    max_continuations = 2
    answer_parts: list[str] = []
    running_messages = list(llm_messages)

    for _ in range(max_continuations + 1):
        response = llm.invoke(running_messages)
        chunk_text = _coerce_content(response.content).strip()
        if chunk_text:
            answer_parts.append(chunk_text)

        metadata = getattr(response, "response_metadata", {}) or {}
        finish_reason = (metadata.get("finish_reason") or "").lower()
        hit_length_limit = finish_reason in {"length", "max_tokens"}

        if not hit_length_limit:
            break

        running_messages.append(AIMessage(content=chunk_text))
        running_messages.append(
            HumanMessage(
                content=(
                    "Continue exactly from where you stopped. "
                    "Do not repeat previous lines."
                )
            )
        )

    answer = "\n".join(part for part in answer_parts if part).strip()

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=answer)],
        "final_answer": answer,
    }



def node_format_output(state: AgentState) -> AgentState:
    answer = format_answer_tool(
        intent=state["intent"],
        final_answer=state["final_answer"],
        chunks=state.get("retrieved_chunks", []),
        synthesized_flow=state.get("synthesized_flow", ""),
        college_filter=state.get("college_filter"),
    )

    print(f"[format_output] len={len(answer)}")

    return {**state, "final_answer": answer}

# graph construction 

def build_agent(api_key=None):
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("Set GROQ_API_KEY")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=key,
        temperature=0,
        max_tokens=3072,
    )

    retriever = Retriever()

    def _parse_intent(state):   return node_parse_intent(state, retriever)
    def _clarify(state):        return node_request_clarification(state)
    def _rag_retriever(state):  return node_rag_retriever(state, retriever)
    def _check_conf(state):     return node_check_confidence(state)
    def _synthesize(state):     return node_synthesize_flow(state, retriever)
    def _generate(state):       return node_generate_response(state, llm)
    def _format(state):         return node_format_output(state)

    workflow = StateGraph(AgentState)

    workflow.add_node("parse_intent",      _parse_intent)
    workflow.add_node("request_clarification", _clarify)
    workflow.add_node("rag_retriever",     _rag_retriever)
    workflow.add_node("check_confidence",  _check_conf)
    workflow.add_node("synthesize_flow",   _synthesize)
    workflow.add_node("generate_response", _generate)
    workflow.add_node("format_output",     _format)

    workflow.set_entry_point("parse_intent")
    workflow.add_conditional_edges(
        "parse_intent",
        should_clarify,
        {"clarify": "request_clarification", "retrieve": "rag_retriever"}
    )
    workflow.add_edge("request_clarification", END)
    workflow.add_edge("rag_retriever", "check_confidence")

    workflow.add_conditional_edges(
        "check_confidence",
        should_retry,
        {"retry": "rag_retriever", "synthesize": "synthesize_flow"}
    )

    workflow.add_edge("synthesize_flow", "generate_response")
    workflow.add_edge("generate_response", "format_output")
    workflow.add_edge("format_output", END)

    graph = workflow.compile()
    print("[agent] LangGraph compiled")
    print(f"[agent] tools loaded: {', '.join(TOOLS_CATALOG.keys())}")

    return graph, retriever

