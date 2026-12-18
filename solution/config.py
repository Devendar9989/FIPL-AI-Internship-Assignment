"""Configuration management and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

VALID_MODULES = (
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
)

MODULE_NOTE_IDS = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}

ERROR_PREFIX_TO_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
    "SYS": "other",
}


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    path = env_path or Path(".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class Settings:
    """Runtime settings for indexing, prediction, and evaluation."""

    candidate_name: str
    embedding_model: str
    index_dir: Path
    modules_dir: Path
    past_tickets_path: Path
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    ollama_host: str
    random_seed: int

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        load_dotenv((root or Path.cwd()) / ".env")
        base = root or Path.cwd()
        return cls(
            candidate_name=os.getenv("CANDIDATE_NAME", "Candidate").strip() or "Candidate",
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
            index_dir=Path(os.getenv("INDEX_DIR", str(base / "index"))),
            modules_dir=Path(os.getenv("MODULES_DIR", str(base / "data" / "modules"))),
            past_tickets_path=Path(
                os.getenv("PAST_TICKETS_PATH", str(base / "data" / "tickets" / "past_tickets.json"))
            ),
            llm_provider=os.getenv("LLM_PROVIDER", "none").strip().lower() or "none",
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").strip(),
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
        )
