from pathlib import Path

DATA_PATH = Path("data/locomo10.json")
TRACE_DB_PATH = Path("runs.sqlite")

# Provider switch: "sarvam" | "groq" | "nim". All three are OpenAI-compatible.
# Models are locked across every system within a run so comparisons stay valid.
PROVIDER = "sarvam"

if PROVIDER == "sarvam":
    BASE_URL = "https://api.sarvam.ai/v2"
    API_KEY_ENV = "SARVAM_API_KEY"
    GEN_MODEL = "glm5.3-flash"
    CALL_INTERVAL_SEC = 0.5
elif PROVIDER == "groq":
    BASE_URL = "https://api.groq.com/openai/v1"
    API_KEY_ENV = "GROQ_API_KEY"
    GEN_MODEL = "openai/gpt-oss-120b"
    CALL_INTERVAL_SEC = 2.0
else:
    BASE_URL = "https://integrate.api.nvidia.com/v1"
    API_KEY_ENV = "NIM_API_KEY"
    GEN_MODEL = "minimaxai/minimax-m3.1-flash"
    CALL_INTERVAL_SEC = 4.0

# The judge may run on a different provider than the generator.
# Set JUDGE_PROVIDER = PROVIDER to use the same one.
JUDGE_PROVIDER = "groq"
JUDGE_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_API_KEY_ENV = "GROQ_API_KEY"
JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_CALL_INTERVAL_SEC = 2.0

EMBED_MODEL = "nvidia/embed-qa-4"

# Strict iso-token budget enforced on every memory system's retrieved context.
MAX_CONTEXT_TOKENS = 1000

# Scope: first 2 conversations (~300 QA pairs) for fast, statistically valid iteration.
CONVERSATION_LIMIT = 2

# Initial smoke slice per conversation; None = all QA pairs.
QA_LIMIT = None

# Actual locomo10.json category ID mapping (differs from paper prose order).
LOCOMO_CATEGORIES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}
