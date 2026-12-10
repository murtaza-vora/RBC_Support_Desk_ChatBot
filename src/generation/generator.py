# =========================================================
# generator.py — Strict Literal + Optional Grounded LLM Mode
# =========================================================

import os
import re
from typing import Dict, List, Optional, Tuple

import requests

# ---------------------------------------------------------
# Abstention / Fallback Message
# ---------------------------------------------------------
ABSTENTION_RESPONSE = (
    "I don't have a verified answer for that right now. "
    "Please contact an RBC Customer Service agent for assistance at "
    "1-800-769-2511 or through RBC Online Banking / the RBC Mobile app."
)

# ---------------------------------------------------------
# Token & Grounding Utilities
# ---------------------------------------------------------
STOPWORDS = {
    "the", "is", "a", "to", "of", "and", "in", "for", "on", "by", "you",
    "your", "or", "we", "with", "at", "from", "as", "an", "it", "be", "are",
    "this", "that", "can", "if", "would", "will", "please", "also", "may",
    "should", "could", "have", "has", "do", "does", "not",
}

_BOILERPLATE_RE = re.compile(
    r"(?:short answer:|details:|important notes:|sources:|no additional information|\[?cit:\d+\]?)",
    re.IGNORECASE,
)
_CIT_RE = re.compile(r"\[?CIT:(\d+)\]?", re.IGNORECASE)


def _simple_tokens(text: str) -> List[str]:
    return [
        t for t in re.findall(r"\w+", text.lower())
        if t not in STOPWORDS
    ]


def is_abstention(text: str) -> bool:
    """Detect whether an answer is a safe abstention / contact-support fallback."""
    if not text:
        return False
    norm = " ".join(re.sub(r"[^a-z\s]", "", text.lower()).split())
    if norm in {"i dont know", "i do not know"}:
        return True
    return "contact an rbc customer service agent" in norm


def _first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return parts[0].strip() if parts else text.strip()


def grounding_details(answer: str, chunks: List[str]) -> Dict:
    """
    Compute token-level grounding score and context overlap between
    an answer and its supporting context chunks.
    """
    if not answer or not answer.strip():
        return {"grounded": False, "grounding_score": 0.0, "context_overlap": 0.0}

    if is_abstention(answer):
        return {"grounded": True, "grounding_score": 1.0, "context_overlap": 0.0}

    if not chunks:
        return {"grounded": False, "grounding_score": 0.0, "context_overlap": 0.0}

    stripped_answer = _BOILERPLATE_RE.sub(" ", answer)
    ans_tokens = set(_simple_tokens(stripped_answer))
    ctx_tokens = set(_simple_tokens(" ".join(chunks)))

    if not ans_tokens:
        return {"grounded": True, "grounding_score": 1.0, "context_overlap": 0.0}

    overlap_tokens = ans_tokens & ctx_tokens
    grounding_score = len(overlap_tokens) / len(ans_tokens)
    context_overlap = len(overlap_tokens) / max(1, len(ans_tokens | ctx_tokens))

    return {
        "grounded": grounding_score >= 0.75,
        "grounding_score": float(grounding_score),
        "context_overlap": float(context_overlap),
    }


def is_grounded(answer: str, chunks: List[str]) -> bool:
    """Return True if answer is grounded in the provided chunks."""
    return bool(grounding_details(answer, chunks)["grounded"])


# ---------------------------------------------------------
# STRICT LITERAL BUILDER (Zero-Hallucination Default / Fallback)
# ---------------------------------------------------------
def _clean_display_text(text: str) -> str:
    """Light display cleanup for scraped punctuation artifacts."""
    t = re.sub(r'"{2,}', '"', text.strip())
    t = re.sub(r"\s+([,.;:?!])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def _split_first_sentence(text: str) -> Tuple[str, str]:
    """Return (first_sentence, remainder) without duplicating text."""
    cleaned = _clean_display_text(text)
    parts = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)
    first = parts[0].strip() if parts else cleaned
    rest = parts[1].strip() if len(parts) > 1 else ""
    return first, rest


def _generate_literal(chunks: List[str]) -> Tuple[str, Dict]:
    first_sentence, first_rest = _split_first_sentence(chunks[0])
    short_answer = f"Short Answer: {first_sentence} [CIT:1]"

    details = []
    if first_rest:
        details.append(f"• [CIT:1] {first_rest}")

    for i, c in enumerate(chunks[1:], start=2):
        literal = _clean_display_text(c)
        if literal and literal != first_sentence:
            details.append(f"• [CIT:{i}] {literal}")

    sources = [f"• CIT:{i}" for i in range(1, len(chunks) + 1)]

    sections = [short_answer]
    if details:
        sections.append("Details:\n" + "\n".join(details))
    sections.append("Sources:\n" + "\n".join(sources))

    final_answer = "\n".join(sections).strip()

    info = grounding_details(final_answer, chunks)
    info["mode"] = "literal"
    info["fallback_used"] = False
    return final_answer, info


# ---------------------------------------------------------
# OPTIONAL GROUNDED LLM SYNTHESIS (Groq / OpenAI)
# ---------------------------------------------------------
def _call_grounded_llm(question: str, chunks: List[str], mode: str) -> Optional[str]:
    if mode == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    elif mode == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        endpoint = "https://api.openai.com/v1/chat/completions"
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    else:
        return None

    if not api_key:
        return None

    context_block = "\n".join(
        f"[CIT:{i}] {c.strip()}" for i, c in enumerate(chunks, start=1)
    )

    system_prompt = (
        "You are an RBC banking FAQ assistant. Answer the user's question using ONLY "
        "the provided verified FAQ excerpts. Do NOT add any outside facts, numbers, or URLs. "
        "Cite every claim inline using [CIT:1], [CIT:2], etc. "
        "Format your response as:\n"
        "Short Answer: <1-2 concise sentences with [CIT:i]>\n"
        "Details:\n"
        "• <key step or fact with [CIT:i]>\n"
        "If the excerpts do not answer the question, respond ONLY with:\n"
        f"{ABSTENTION_RESPONSE}"
    )

    user_prompt = f"Question: {question}\n\nVerified FAQ Excerpts:\n{context_block}"

    try:
        resp = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "max_tokens": 350,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


# ---------------------------------------------------------
# MAIN ANSWER GENERATOR
# ---------------------------------------------------------
def generate_answer(
    question: str,
    chunks: List[str],
    mode: Optional[str] = None,
) -> Tuple[str, Dict]:
    """
    Generate a grounded answer from retrieved RBC chunks.
    Honors GEN_MODE env var:
        • 'local' / 'literal' (default): zero-hallucination literal mode
        • 'groq' / 'openai': grounded LLM synthesis with post-generation
          citation + grounding verification and automatic literal fallback
    """
    if not chunks:
        return ABSTENTION_RESPONSE, {
            "grounded": True,
            "grounding_score": 1.0,
            "context_overlap": 0.0,
            "mode": "abstention",
            "fallback_used": False,
        }

    gen_mode = (mode or os.getenv("GEN_MODE", "local")).lower().strip()
    enforce_grounding = os.getenv("ENFORCE_GROUNDING", "true").lower() == "true"

    if gen_mode in {"groq", "openai"}:
        llm_answer = _call_grounded_llm(question, chunks, gen_mode)
        if llm_answer:
            if is_abstention(llm_answer):
                return ABSTENTION_RESPONSE, {
                    "grounded": True,
                    "grounding_score": 1.0,
                    "context_overlap": 0.0,
                    "mode": gen_mode,
                    "fallback_used": False,
                }

            info = grounding_details(llm_answer, chunks)
            cited_ids = {int(m.group(1)) for m in _CIT_RE.finditer(llm_answer)}
            valid_cits = bool(cited_ids) and all(1 <= cid <= len(chunks) for cid in cited_ids)

            if not enforce_grounding or (info["grounded"] and valid_cits):
                info["mode"] = gen_mode
                info["fallback_used"] = False
                return llm_answer, info

        # Fallback to zero-hallucination literal mode if LLM failed or was ungrounded
        literal_answer, literal_info = _generate_literal(chunks)
        literal_info["fallback_used"] = True
        return literal_answer, literal_info

    return _generate_literal(chunks)
