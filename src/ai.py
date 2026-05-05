import json
from openai import OpenAI
import config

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
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def generate_related_concepts(text: str) -> list[dict]:
    prompt = _PROMPT.format(n=config.MAX_RELATED, text=text)
    response = get_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("concepts", [])
