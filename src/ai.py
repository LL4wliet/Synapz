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
