import os
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

MAX_RELATED = 3
MIN_STRENGTH = 0.6
MAX_EDGES_PER_NODE = 5

SIMILARITY_REJECT = 0.90
SIMILARITY_WARN   = 0.80
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
VALIDATOR_VERSION = "v1"

SEED_CONFIDENCE = 0.95
