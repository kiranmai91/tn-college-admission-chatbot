import json
from pathlib import Path

INPUT_PATH  = Path("cleaned_colleges.json")
OUTPUT_PATH = Path("chunks.json")

MAX_CHUNK_CHARS   = 600  
RECURSIVE_OVERLAP = 80

DOCUMENT_SIGNAL_KEYWORDS = [
    "certificate", "mark sheet", "marksheet", "transfer certificate",
    "community certificate", "aadhar", "aadhaar", "passport", "photograph",
    "photos", "original", "photocopy", "xerox", "id proof", "identity",
    "10th", "12th", "hsc", "sslc", "qualifying exam", "birth certificate",
    "migration", "conduct certificate", "nativity", "income certificate",
    "documents required", "required documents", "bring the following",
    "submit the following", "upload", "attested",
]


def iterative_split(text, max_chars=MAX_CHUNK_CHARS, overlap=RECURSIVE_OVERLAP):
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []

    for sep in ["\n\n", "\n", ". ", "! ", "? ", ", ", " "]:
        parts = text.split(sep)
        if len(parts) < 2:
            continue
        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                carry = current[-overlap:] if len(current) > overlap else current
                current = carry + (sep if carry else "") + part
        if current.strip():
            chunks.append(current.strip())
        step = max(max_chars - overlap, 1)
        result = []
        for c in chunks:
            if len(c) <= max_chars:
                result.append(c)
            else:
                result.extend(c[i:i+max_chars].strip() for i in range(0, len(c), step))
        return [r for r in result if r]

    step = max(max_chars - overlap, 1)
    return [text[i:i+max_chars].strip() for i in range(0, len(text), step) if text[i:i+max_chars].strip()]


def has_real_content(text, min_content_lines=2):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    content_lines = [
        l for l in lines
        if l not in ("Admission Process:", "Courses offered:", "How to apply (step-by-step):",
                     "Required documents for admission:", "Important dates / deadlines:",
                     "Latest news:", "(continued)")
        and not l.startswith("College:")
    ]
    return len(content_lines) >= min_content_lines


def split_text(text, header=""):
    full = header + text
    if len(full) <= MAX_CHUNK_CHARS:
        return [full.strip()]
    parts = iterative_split(text)
    result = []
    short_header = header.split("\n")[0] + "\n(continued)\n" if header else ""
    for i, part in enumerate(parts):
        pfx = header if i == 0 else short_header
        result.append((pfx + part).strip())
    return result

def extract_document_sentences(steps, other):
    found, seen = [], set()

    # From steps
    for step in steps:
        if any(kw in step.lower() for kw in DOCUMENT_SIGNAL_KEYWORDS):
            clean = step.strip()
            if clean and clean not in seen:
                found.append(clean)
                seen.add(clean)

    # 🔥 NEW: Extract from "other"
    for section in other.values():
        for item in section:
            if any(kw in item.lower() for kw in DOCUMENT_SIGNAL_KEYWORDS):
                clean = item.strip()
                if clean and clean not in seen:
                    found.append(clean)
                    seen.add(clean)

    return found


def build_courses_chunks(college):
    courses = college.get("courses", {})
    if not courses:
        return []
    name  = college["college_name"]
    news  = college.get("news", [])
    lines = [f"College: {name}", "Courses offered:"]

    for c in courses.values():
        line = f"  • {c.get('course_name','?')} | Duration: {c.get('duration') or 'N/A'} | Fees: {c.get('fees') or 'Not disclosed'}"
        if c.get("seats") and c.get("seats") != "Online":
            line += f" | Seats: {c['seats']}"
        if c.get("accepted_exams"):
            line += f" | Accepted Exams: {', '.join(c['accepted_exams'])}"
        if c.get("offered_by"):
            line += f" | Offered by: {c['offered_by']}"
        lines.append(line)

    if news:
        lines.append("\nLatest news:")
        for item in news[:5]:
            lines.append(f"  - {item}")

    texts  = split_text("\n".join(lines))
    result = []
    for i, text in enumerate(texts):
        if not has_real_content(text):
            continue
        cid = f"{name}::courses" if len(texts) == 1 else f"{name}::courses::{i}"
        result.append({"chunk_id": cid, "chunk_type": "courses",
                        "college_name": name, "text": text,
                        "metadata": {"college_name": name}})
    return result


def build_admission_chunks(college):
    ap    = college.get("admission_process", {})
    steps = ap.get("steps", [])
    dates = ap.get("dates", [])
    other = ap.get("other", {})

    if len(steps) < 2 and not dates:
        return []

    name  = college["college_name"]
    lines = [f"College: {name}", "Admission Process:"]

    if steps:
        lines.append("\nHow to apply (step-by-step):")
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")

    if dates:
        lines.append("\nImportant dates / deadlines:")
        for d in dates:
            lines.append(f"  - {d}")

    texts  = split_text("\n".join(lines))
    result = []
    for i, text in enumerate(texts):
        if not has_real_content(text):
            continue
        cid = f"{name}::admission" if len(texts) == 1 else f"{name}::admission::{i}"
        result.append({"chunk_id": cid, "chunk_type": "admission",
                        "college_name": name, "text": text,
                        "metadata": {"college_name": name}})
    return result


def build_documents_inferred_chunk(college):
    ap = college.get("admission_process", {})
    steps = ap.get("steps", [])
    other = ap.get("other", {})

    doc_sentences = extract_document_sentences(steps, other)

    if len(doc_sentences) < 1:
        return None

    name  = college["college_name"]
    lines = [f"College: {name}", "Documents mentioned:"]
    for i, sent in enumerate(doc_sentences, 1):
        lines.append(f"  {i}. {sent}")

    return {"chunk_id": f"{name}::documents_inferred",
            "chunk_type": "documents_inferred",
            "college_name": name,
            "text": "\n".join(lines),
            "metadata": {"college_name": name}}


def build_eligibility_chunk(college):
    steps = college.get("admission_process", {}).get("steps", [])
    elig = [s for s in steps if "eligib" in s.lower() or "criteria" in s.lower()]
    if not elig:
        return None

    name = college["college_name"]
    lines = [f"College: {name}", "Eligibility criteria:"]
    for i, e in enumerate(elig, 1):
        lines.append(f"  {i}. {e}")

    return {"chunk_id": f"{name}::eligibility",
            "chunk_type": "eligibility",
            "college_name": name,
            "text": "\n".join(lines),
            "metadata": {"college_name": name}}


def build_dates_chunk(college):
    dates = college.get("admission_process", {}).get("dates", [])
    if not dates:
        return None

    name = college["college_name"]
    lines = [f"College: {name}", "Important dates:"]
    for d in dates:
        lines.append(f"  - {d}")

    return {"chunk_id": f"{name}::dates",
            "chunk_type": "dates",
            "college_name": name,
            "text": "\n".join(lines),
            "metadata": {"college_name": name}}

def main():
    with open(INPUT_PATH, encoding="utf-8") as f:
        data = json.load(f)

    all_chunks = []

    for college in data.values():
        all_chunks += build_courses_chunks(college)
        all_chunks += build_admission_chunks(college)

        for fn in [
            build_documents_inferred_chunk,
            build_eligibility_chunk,
            build_dates_chunk
        ]:
            chunk = fn(college)
            if chunk:
                all_chunks.append(chunk)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Chunks generated: {len(all_chunks)}")


if __name__ == "__main__":
    main()