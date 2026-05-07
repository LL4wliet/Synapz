import json
import logging
from math import sqrt
from openai import OpenAI
import config

_logger = logging.getLogger(__name__)

_client = None

_PROMPT = """You are a precise knowledge extraction system.

Task: Generate exactly {n} highly relevant related concepts for the input below.

Rules:
- No metaphors or vague ideas
- Each concept must be directly connected to the input
- Return ONLY valid JSON, nothing else

Input: "{text}"

Output format:
{{"concepts": [{{"text": "concept name", "type": "concept|claim|question", "strength": 0.0}}]}}"""

_VALIDATE_PROMPT = """You are a knowledge quality filter.

Seed concept: "{seed}"

For each candidate below, determine:
1. Is it directly relevant to the seed (not loosely associated)?
2. Is it specific (reject vague words: things, stuff, impact, aspects, factors)?

Return ONLY valid JSON:
{{"results": [{{"text": "...", "valid": true, "confidence": 0.0, "reason": "vague|irrelevant|"}}]}}

Candidates:
{candidates}"""

_CONTRADICTION_PROMPT = """You are a strict logical evaluator.

Determine if any of the candidate concepts directly CONTRADICT any of the existing concepts.

Rules:
- Only mark TRUE contradictions (not different topics, not loosely related)
- Ignore vague or unrelated comparisons
- Be conservative — only return clear contradictions

Return ONLY valid JSON:
{{"pairs": [{{"a": "candidate", "b": "existing"}}]}}

Seed: "{seed}"

Candidates:
{candidates}

Existing:
{existing}"""

_SUMMARY_PROMPT = """You are a reasoning assistant.

Given the following reasoning paths, produce a clear and concise explanation.

Paths:
{paths}

Explain the idea step by step in simple terms."""


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set in .env")
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(y * y for y in b))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        response = get_client().embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]
    except Exception as e:
        _logger.error(f"EMBED_FAIL: {e}")
        return []


def generate_related_concepts(text: str) -> list[dict]:
    safe_text = text.replace("{", "{{").replace("}", "}}")
    prompt = _PROMPT.format(n=config.MAX_RELATED, text=safe_text)
    response = get_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    try:
        data = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return []
    return data.get("concepts", [])


def validate_concepts(seed: str, candidates: list[dict]) -> dict:
    if not candidates:
        return {"accepted": [], "rejected": []}

    safe_seed = seed.replace("{", "{{").replace("}", "}}")
    candidates_text = "\n".join(f"- {c['text']}" for c in candidates)
    prompt = _VALIDATE_PROMPT.format(seed=safe_seed, candidates=candidates_text)

    response = get_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    try:
        data = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError as e:
        _logger.error(f"VALIDATE_JSON_ERROR: {e}")
        return {"accepted": [], "rejected": []}

    candidate_map = {c["text"].strip(): c for c in candidates}
    accepted, rejected = [], []

    for r in data.get("results", []):
        original = candidate_map.get(r.get("text", "").strip())
        if not original:
            continue
        if r.get("valid", False):
            accepted.append({**original, "confidence": float(r.get("confidence", 0.7))})
        else:
            rejected.append({"text": r["text"], "reason": r.get("reason", "irrelevant")})

    return {"accepted": accepted, "rejected": rejected}


def detect_contradictions(
    seed: str, candidates: list[str], existing: list[str]
) -> list[tuple[str, str]]:
    if not candidates or not existing:
        return []

    safe_seed = seed.replace("{", "{{").replace("}", "}}")
    candidates_text = "\n".join(f"- {c}" for c in candidates)
    existing_text = "\n".join(f"- {e}" for e in existing)
    prompt = _CONTRADICTION_PROMPT.format(
        seed=safe_seed, candidates=candidates_text, existing=existing_text
    )

    response = get_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    try:
        data = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError as e:
        _logger.error(f"CONTRADICTION_JSON_ERROR: {e}")
        return []

    all_texts = set(candidates) | set(existing)
    seen: set[frozenset] = set()
    result: list[tuple[str, str]] = []

    for pair in data.get("pairs", []):
        a = pair.get("a", "").strip()
        b = pair.get("b", "").strip()
        if a not in all_texts or b not in all_texts or a == b:
            continue
        key = frozenset([a, b])
        if key in seen:
            continue
        seen.add(key)
        result.append((a, b))

    return result


def summarize_reasoning(paths: list[str]) -> str:
    if not paths:
        return ""

    paths_text = "\n".join(f"- {p.replace('{', '{{').replace('}', '}}')}" for p in paths)
    prompt = _SUMMARY_PROMPT.format(paths=paths_text)

    try:
        response = get_client().chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""
    except Exception as e:
        _logger.error(f"SUMMARIZE_FAIL: {e}")
        return ""
