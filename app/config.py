from datetime import date
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
KB_DOCS_DIR = BASE_DIR / "app" / "kb" / "docs"
DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "opsledger.db")))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "LOW").strip().upper()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# Pinned reference date keeps all policy window math 100% reproducible
REFERENCE_DATE = date.fromisoformat(os.getenv("REFERENCE_DATE", "2026-12-30"))
ADDENDUM_EFFECTIVE_DATE = date(2026, 11, 15)

# Hard execution guardrails
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_CHAOS_RETRIES = int(os.getenv("MAX_CHAOS_RETRIES", "3"))

# USD per 1M tokens for per-ticket cost telemetry
MODEL_PRICING_PER_1M = {
    "gemini-3.5-flash-lite": {"input": 0.15, "output": 0.60},
    "gemini-3.5-flash": {"input": 0.50, "output": 2.50},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-helium": {"input": 0.50, "output": 2.50},
    "gemini-4-helium": {"input": 0.50, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}
