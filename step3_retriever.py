
from pathlib import Path
from typing import Literal
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rapidfuzz import process, fuzz

DB_PATH    = Path("chroma_db")
COLLECTION = "tn_colleges"
MODEL_NAME = "all-MiniLM-L6-v2"

CONFIDENCE_THRESHOLD = 0.35
TOP_K_DEFAULT        = 5

ChunkType = Literal["courses", "admission", "documents", "documents_inferred", "eligibility", "all"]

INTENT_KEYWORDS: dict[str, list[str]] = {
    "documents": [
        "document","documents","certificate","marksheet","mark sheet",
        "score card","id proof","required","checklist","bring","submit",
        "original","photocopy","transfer certificate","community certificate",
        "what do i need","what should i carry","aadhar","passport","photo"
    ],
    "admission": [
        "how to apply","apply","process","steps","procedure","deadline",
        "schedule","counselling","seat allotment","registration",
        "admission process"
    ],
    "courses": [
        "course","courses","branch","fee","fees","seat","intake","exam",
        "entrance","duration","btech","mtech","mba","cse","ece","civil"
    ],
    "eligibility": [
        "eligibility","criteria","eligible","requirement"
    ]
}


def detect_intent(query: str) -> ChunkType:
    q = query.lower()
    scores = {t: 0 for t in INTENT_KEYWORDS}
    for chunk_type, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in q:
                scores[chunk_type] += 1
    best = max(scores, key=lambda t: scores[t])
    return best if scores[best] > 0 else "all"


def _tokenize(text: str) -> set:
    import re
    stop = {
    "college","of","engineering","technology","for","and","the",
    "in","at","a","an","to","is","what","how","do","i","need",
    "are","admission","course","fees"}
    tokens = set(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())
    return tokens - stop


def _is_generic_anna_university_query(query: str) -> bool:
    q = query.lower()
    if "anna university" not in q:
        return False

    # If user already specifies a campus/location, do not force Chennai.
    disambiguators = {
        "regional", "campus", "madurai", "coimbatore", "tirunelveli",
        "trichy", "tiruchirappalli", "bit", "ceg", "mit", "act", "chrompet", "guindy", "chennai",
    }
    return not any(token in q for token in disambiguators)


def _is_anna_university_chennai_name(name: str) -> bool:
    n = name.lower()
    if "anna university" not in n:
        return False
    if "chennai" not in n:
        return False
    if "regional campus" in n:
        return False
    return True


def fuzzy_college_match(query: str, all_college_names: list[str]) -> str | None:
    # FIRST: token overlap with stricter threshold to avoid false positives.
    q_tokens = _tokenize(query)
    best_name, best_score = None, 0
    best_fuzzy = 0

    for name in all_college_names:
        name_tokens = _tokenize(name)
        overlap = len(q_tokens & name_tokens)
        fuzzy_val = fuzz.token_set_ratio(query, name)
        if overlap > best_score or (overlap == best_score and fuzzy_val > best_fuzzy):
            best_score = overlap
            best_name = name
            best_fuzzy = fuzzy_val

    if best_name and best_score >= 2:
        return best_name

    # Moderate-confidence rule: accept a distinct non-generic token match.
    generic = {
        "document", "documents", "certificate", "certificates", "required",
        "admission", "eligibility", "criteria", "course", "courses", "fees",
        "exam", "exams", "engineering", "technology", "college", "university",
        "institute", "campus", "process", "steps"
    }
    if best_name and best_score >= 1:
        name_tokens = _tokenize(best_name)
        for tok in q_tokens:
            if len(tok) >= 5 and tok not in generic and tok in name_tokens:
                return best_name

    # Fuzzy fallback with ambiguity guard.
    top_matches = process.extract(query, all_college_names, scorer=fuzz.token_set_ratio, limit=2)
    if top_matches:
        top_name, top_score, _ = top_matches[0]
        second_score = top_matches[1][1] if len(top_matches) > 1 else 0
        if top_score >= 75 and (top_score - second_score) >= 5:
            return top_name

    return None


def rank_college_candidates(query: str, all_college_names: list[str], limit: int = 5) -> list[dict]:
    """Return ranked college candidates with a normalized confidence score (0..1)."""
    q_tokens = _tokenize(query)
    candidates = []

    prefer_chennai_anna = _is_generic_anna_university_query(query)

    for name in all_college_names:
        name_tokens = _tokenize(name)
        overlap = len(q_tokens & name_tokens)
        fuzzy_score = fuzz.token_set_ratio(query, name)
        overlap_ratio = (overlap / max(len(q_tokens), 1)) if q_tokens else 0.0

        # Weighted blend favors semantic/fuzzy while still rewarding exact token overlap.
        confidence = (0.55 * (fuzzy_score / 100.0)) + (0.45 * overlap_ratio)
        if prefer_chennai_anna and _is_anna_university_chennai_name(name):
            confidence += 0.08

        candidates.append({
            "college_name": name,
            "confidence": round(confidence, 4),
            "fuzzy_score": fuzzy_score,
            "token_overlap": overlap,
        })

    candidates.sort(key=lambda x: (x["confidence"], x["fuzzy_score"], x["token_overlap"]), reverse=True)
    return candidates[:limit]

def keyword_score(query: str, text: str) -> int:
    q_words = set(query.lower().split())
    t_words = set(text.lower().split())
    return len(q_words & t_words)


def _extract_relevant_lines(text: str, keywords: list[str], max_lines: int = 8) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    selected: list[str] = []
    seen = set()

    for ln in lines:
        lower_ln = ln.lower()
        if any(kw in lower_ln for kw in keywords):
            norm = lower_ln.strip()
            if norm not in seen:
                selected.append(ln)
                seen.add(norm)
        if len(selected) >= max_lines:
            break

    return selected


def _clean_step_line(line: str) -> str:
    import re

    cleaned = line.strip()
    cleaned = re.sub(r"^[-•*\d.\)\s]+", "", cleaned)
    return cleaned.strip()


def _is_useful_step_line(line: str) -> bool:
    lower_ln = line.strip().lower()
    if not lower_ln:
        return False

    blocked_exact = {
        "admission process:",
        "how to apply (step-by-step):",
        "required documents for admission:",
        "important dates / deadlines:",
        "important dates:",
        "documents mentioned:",
        "eligibility criteria:",
    }
    if lower_ln in blocked_exact:
        return False

    if lower_ln.startswith("college:"):
        return False

    if len(lower_ln) < 12:
        return False

    return True


class Retriever:

    @staticmethod
    def _intent_type_priority(intent: ChunkType, chunk_type: str | None) -> int:
        if intent == "all":
            return 1
        if intent == "documents":
            return 3 if chunk_type == "documents" else 2 if chunk_type == "documents_inferred" else 1 if chunk_type == "admission" else 0
        if intent == "eligibility":
            return 3 if chunk_type == "eligibility" else 2 if chunk_type == "admission" else 0
        return 3 if chunk_type == intent else 0

    def __init__(self):
        ef = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
        client = chromadb.PersistentClient(path=str(DB_PATH))
        self.collection = client.get_collection(name=COLLECTION, embedding_function=ef)

        all_meta = self.collection.get(include=["metadatas"])
        self._all_college_names = list({
            m["college_name"] for m in all_meta["metadatas"]
        })

          # Initialized retriever; quiet startup for clean logs.


    def _raw_query(self, query: str, top_k: int, where: dict | None):
        kwargs = dict(query_texts=[query], n_results=top_k)
        if where:
            kwargs["where"] = where

        try:
            res = self.collection.query(**kwargs)
        except Exception as e:
            print(f"[Retriever] query error: {e}")
            return []

        output = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            output.append({
                "college_name": meta.get("college_name"),
                "chunk_type": meta.get("chunk_type"),
                "text": doc,
                "distance": round(dist, 4),
                "confidence": "high" if dist < CONFIDENCE_THRESHOLD else "low",
                "score": keyword_score(query, doc)
            })

        # Prefer high-confidence + lexical overlap, then lower distance.
        output.sort(key=lambda x: (x["confidence"] == "high", x["score"], -x["distance"]), reverse=True)

        return output

    def _build_inferred_fallback(self, intent: ChunkType, query: str, college_filter: str | None, top_k: int):
        if not college_filter:
            return []

        admission_where = {
            "$and": [
                {"college_name": {"$eq": college_filter}},
                {"chunk_type": {"$eq": "admission"}},
            ]
        }
        admission_chunks = self._raw_query(query, top_k, admission_where)
        if not admission_chunks:
            return []

        if intent == "eligibility":
            keys = ["eligib", "criteria", "eligible", "minimum", "required", "class 12", "jee", "tnea", "cutoff"]
            title = "Eligibility (rule-based fallback from admission process)"
        elif intent == "documents":
            keys = ["document", "certificate", "marksheet", "id", "proof", "upload", "original", "photocopy", "passport", "photo"]
            title = "Documents (rule-based fallback from admission process)"
        else:
            return []

        inferred_results = []
        for chunk in admission_chunks:
            lines = _extract_relevant_lines(chunk["text"], keys, max_lines=8)
            if not lines:
                # Keep this strict but useful: include first admission lines for model inference.
                lines = [ln.strip() for ln in chunk["text"].splitlines() if ln.strip()][:8]

            inferred_text = f"College: {chunk['college_name']}\n{title}:\n" + "\n".join(
                f"- {ln}" for ln in lines
            )

            inferred_results.append({
                "college_name": chunk["college_name"],
                "chunk_type": "eligibility" if intent == "eligibility" else "documents_inferred",
                "text": inferred_text,
                "distance": chunk["distance"],
                "confidence": chunk["confidence"],
                "score": chunk["score"] + 2,
                "fallback_note": "Rule-based fallback: extracted from admission process because explicit section is sparse or missing.",
            })

        return inferred_results


    def resolve_college(self, query: str) -> str | None:
        return fuzzy_college_match(query, self._all_college_names)

    def get_college_candidates(self, query: str, limit: int = 3) -> list[dict]:
        return rank_college_candidates(query, self._all_college_names, limit=limit)

    def resolve_college_with_confidence(self, query: str) -> tuple[str | None, float, list[dict]]:
        ranked = self.get_college_candidates(query, limit=5)
        if not ranked:
            return None, 0.0, []

        if _is_generic_anna_university_query(query):
            chennai = next((c for c in ranked if _is_anna_university_chennai_name(c["college_name"])), None)
            if chennai:
                return chennai["college_name"], chennai["confidence"], ranked

        top = ranked[0]
        second_conf = ranked[1]["confidence"] if len(ranked) > 1 else 0.0
        margin = top["confidence"] - second_conf
        q_tokens = _tokenize(query)
        top_tokens = _tokenize(top["college_name"])
        second_tokens = _tokenize(ranked[1]["college_name"]) if len(ranked) > 1 else set()

        generic = {
            "document", "documents", "certificate", "certificates", "required",
            "admission", "eligibility", "criteria", "course", "courses", "fees",
            "exam", "exams", "engineering", "technology", "college", "university",
            "institute", "campus", "process", "steps",
        }

        unique_query_token = any(
            len(tok) >= 5 and tok not in generic and tok in top_tokens and tok not in second_tokens
            for tok in q_tokens
        )

        # Strong signal override: accept obvious matches with high fuzzy + meaningful token overlap.
        strong_match = top["fuzzy_score"] >= 85 and top["token_overlap"] >= 1
        if unique_query_token and top["fuzzy_score"] >= 60:
            strong_match = True

        # Ambiguity guard: low confidence or tiny margin means "ask user" unless strong match.
        if not strong_match and (top["confidence"] < 0.56 or margin < 0.05):
            return None, top["confidence"], ranked

        return top["college_name"], top["confidence"], ranked
    
 # main query

    def query(self, user_query: str, top_k: int = TOP_K_DEFAULT,
              college_filter: str | None = None,
              chunk_type: ChunkType | None = None):

        intent = chunk_type or detect_intent(user_query)

        if college_filter is None:
            college_filter = self.resolve_college(user_query)

        # quiet: logging removed for submission

        def _where(ct):
            if college_filter and ct != "all":
                return {"$and":[{"college_name":{"$eq":college_filter}},
                               {"chunk_type":{"$eq":ct}}]}
            elif college_filter:
                return {"college_name":{"$eq":college_filter}}
            elif ct != "all":
                return {"chunk_type":{"$eq":ct}}
            return None

        results = self._raw_query(user_query, top_k, _where(intent))

        if not results or all(r["confidence"]=="low" for r in results):
            relaxed_where = {"college_name":{"$eq":college_filter}} if college_filter else None
            relaxed = self._raw_query(user_query, top_k, relaxed_where)
            results = results + relaxed

        if intent == "documents":
            explicit_ok = any(r["confidence"]=="high" for r in results)

            if not explicit_ok:
                inferred = self._raw_query(user_query, top_k, _where("documents_inferred"))
                if inferred:
                    results = inferred + results
                else:
                    inferred_rules = self._build_inferred_fallback("documents", user_query, college_filter, top_k)
                    if inferred_rules:
                        results = inferred_rules + results

        if intent == "eligibility":
            eligibility_ok = any(r["chunk_type"] == "eligibility" for r in results)
            if not eligibility_ok:
                inferred_rules = self._build_inferred_fallback("eligibility", user_query, college_filter, top_k)
                if inferred_rules:
                    results = inferred_rules + results

        seen = set()
        final = []
        for r in results:
            key = (r["college_name"], r["chunk_type"], r["text"][:50])
            if key not in seen:
                final.append(r)
                seen.add(key)

        # Final intent-aware reranking to keep relevant chunk types first.
        final.sort(
            key=lambda r: (
                self._intent_type_priority(intent, r.get("chunk_type")),
                r["confidence"] == "high",
                r.get("score", 0),
                -r["distance"],
            ),
            reverse=True,
        )

        return final[:top_k]

    def query_college(self, college_name: str):
        res = self.collection.get(where={"college_name":{"$eq":college_name}})
        profile = {}
        for doc, meta in zip(res["documents"], res["metadatas"]):
            profile.setdefault(meta.get("chunk_type","unknown"), []).append(doc)
        return profile

    def synthesize_step_by_step_flow(self, query: str, intent: ChunkType, college_filter: str | None, max_steps: int = 8) -> str:
        """
        Rule-based synthesis tool: builds a compact step-by-step flow from all chunks
        of the selected college. This is used as augmented context for the LLM when
        explicit structured steps are sparse.
        """
        if not college_filter:
            return ""

        profile = self.query_college(college_filter)
        candidate_texts: list[str] = []
        for ctype in ("admission", "eligibility", "documents", "documents_inferred"):
            candidate_texts.extend(profile.get(ctype, []))

        if not candidate_texts:
            return ""

        keyword_map = {
            "admission": [
                "apply", "application", "register", "counselling", "seat", "allotment",
                "deadline", "payment", "submit", "verify", "admission"
            ],
            "documents": [
                "document", "certificate", "marksheet", "upload", "id", "proof",
                "original", "photocopy", "passport", "photo"
            ],
            "eligibility": [
                "eligib", "criteria", "minimum", "required", "class 12", "jee", "tnea", "cutoff"
            ],
            "all": [
                "apply", "register", "document", "certificate", "eligib", "deadline", "admission"
            ],
        }

        keys = keyword_map.get(intent, keyword_map["all"])
        picked: list[str] = []
        seen = set()

        for text in candidate_texts:
            lines = _extract_relevant_lines(text, keys, max_lines=max_steps)
            for ln in lines:
                cleaned_ln = _clean_step_line(ln)
                if not _is_useful_step_line(cleaned_ln):
                    continue
                normalized = cleaned_ln.lower()
                if normalized and normalized not in seen:
                    picked.append(cleaned_ln)
                    seen.add(normalized)
                if len(picked) >= max_steps:
                    break
            if len(picked) >= max_steps:
                break

        if not picked:
            # Fallback to first non-empty lines from admission text so the LLM can still infer.
            admission = profile.get("admission", [])
            for text in admission:
                for ln in [x.strip() for x in text.splitlines() if x.strip()][:max_steps]:
                    cleaned_ln = _clean_step_line(ln)
                    if not _is_useful_step_line(cleaned_ln):
                        continue
                    normalized = cleaned_ln.lower()
                    if normalized and normalized not in seen:
                        picked.append(cleaned_ln)
                        seen.add(normalized)
                    if len(picked) >= max_steps:
                        break
                if len(picked) >= max_steps:
                    break

        if not picked:
            return ""

        lines = [f"{i}. {step}" for i, step in enumerate(picked[:max_steps], 1)]
        title = f"SYNTHESIZED STEP-BY-STEP FLOW (rule-based) for {college_filter}"
        return title + "\n" + "\n".join(lines)
