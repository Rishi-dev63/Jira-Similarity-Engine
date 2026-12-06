"""Configuration loaded from environment variables / .env file."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_QUERY_INSTRUCTION = (
    "Given a customer support issue description, retrieve historical support "
    "issues that describe the same problem"
)


@dataclass(frozen=True)
class ModelPreset:
    """Everything needed to use one embedding model. Thresholds apply to the rank-1 similarity and
    come from the manual verification in reports/final_reports/ (each model has its own scale)."""
    key: str                          # short name used in the database and on the command line
    label: str
    hf_id: str                        # Hugging Face model id
    dim: int
    threshold: float                  # "likely match" cut-off (best F1 in the manual verification)
    strong_threshold: float           # "strong match" cut-off (high precision)
    query_prompt: str | None = None   # prefix/instruction for the searched (new) ticket
    doc_prompt: str | None = None     # prefix for stored (historical) tickets
    trust_remote_code: bool = False
    padding_left: bool = False        # Qwen3 needs left padding (last-token pooling)
    verified: bool = True             # threshold checked by hand?


MODEL_PRESETS: dict[str, ModelPreset] = {m.key: m for m in [
    ModelPreset("qwen3-0.6b", "Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", 1024, 0.76, 0.80,
                query_prompt=f"Instruct: {DEFAULT_QUERY_INSTRUCTION}\nQuery:", padding_left=True),
    ModelPreset("bge-m3", "BGE-M3", "BAAI/bge-m3", 1024, 0.73, 0.80),
    ModelPreset("arctic-l-v2", "Snowflake Arctic Embed L v2.0", "Snowflake/snowflake-arctic-embed-l-v2.0", 1024,
                0.60, 0.80, query_prompt="query: "),
    ModelPreset("gte-large-v1.5", "GTE-Large-EN-v1.5", "Alibaba-NLP/gte-large-en-v1.5", 1024, 0.83, 0.88,
                trust_remote_code=True, verified=False),
]}
MODEL_ALIASES = {"qwen": "qwen3-0.6b", "qwen3": "qwen3-0.6b", "bge": "bge-m3", "bgem3": "bge-m3",
                 "arctic": "arctic-l-v2", "snowflake": "arctic-l-v2", "gte": "gte-large-v1.5"}
DEFAULT_MODEL = "bge-m3"   # recommended after the manual verification (reports/final_reports/)


def resolve_model(name: str | None) -> ModelPreset:
    """Preset key ("bge-m3"), alias ("bge"), or Hugging Face id ("BAAI/bge-m3"). Any other Hugging Face
    id is used as a custom model: then EMBEDDING_DIM is required and QUERY_PROMPT / DOC_PROMPT,
    SIMILARITY_THRESHOLD, EMBEDDING_TRUST_REMOTE_CODE are read from the environment."""
    raw = (name or DEFAULT_MODEL).strip()
    k = raw.lower()
    if k in MODEL_PRESETS:
        return MODEL_PRESETS[k]
    if k in MODEL_ALIASES:
        return MODEL_PRESETS[MODEL_ALIASES[k]]
    for preset in MODEL_PRESETS.values():
        if preset.hf_id.lower() == k:
            return preset
    if "/" not in raw:
        raise ConfigError(f"Unknown embedding model {raw!r}. Use one of: {', '.join(MODEL_PRESETS)} "
                          "(or a Hugging Face model id such as org/model-name).")
    dim = _env_int("EMBEDDING_DIM", 0)
    if dim <= 0:
        raise ConfigError(f"Custom model {raw!r}: set EMBEDDING_DIM to its vector size.")
    thr = _env_float("SIMILARITY_THRESHOLD", 0.75)
    return ModelPreset(
        key=re.sub(r"[^a-z0-9._-]+", "-", k.split("/")[-1]).strip("-"), label=raw, hf_id=raw, dim=dim,
        threshold=thr, strong_threshold=max(thr, _env_float("STRONG_THRESHOLD", thr + 0.05)),
        query_prompt=_env("QUERY_PROMPT"), doc_prompt=_env("DOC_PROMPT"),
        trust_remote_code=(_env("EMBEDDING_TRUST_REMOTE_CODE", "false") or "").lower() in {"1", "true", "yes"},
        verified=False,
    )


class ConfigError(Exception):
    pass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_date(name: str) -> date | None:
    raw = _env(name)
    if raw is None:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be YYYY-MM-DD, got {raw!r}") from exc


def _env_float(name: str, default: float | None) -> float | None:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "y", "on"}


DEFAULT_STATUSES = ("Closed", "Done", "Not a bug", "Permanent Fix Needed", "Permanent Fix Not Required")


def quote_list(values) -> str:
    return ", ".join('"' + v.replace('"', '\\"') + '"' for v in values)


@dataclass(frozen=True)
class Settings:
    # Jira (read-only)
    jira_base_url: str | None
    jira_email: str | None
    jira_api_token: str | None = field(repr=False)   # never printed
    jira_project_key: str
    jira_status: str                 # the "Not a bug" status name (used for labels)
    jira_statuses: tuple[str, ...]   # statuses ingested into the historical table
    jira_created_on_or_before: date
    jira_product_field: str
    jira_rca_field: str              # field holding the RCA (stored + returned, not embedded)
    jira_page_size: int
    jira_timeout_seconds: int
    jira_max_retries: int

    # Database
    database_url: str

    # Embeddings
    model: ModelPreset               # EMBEDDING_MODEL in .env, or --model on the command line
    similarity_threshold: float      # --threshold > SIMILARITY_THRESHOLD > the model's default
    threshold_from_env: float | None
    embedding_device: str | None
    embedding_model_path: str | None  # local folder with the model files (Docker image); else Hugging Face
    embedding_max_seq_length: int
    embedding_batch_size: int

    # Search / API
    top_k: int                       # matches returned (only those >= similarity_threshold)
    require_rca: bool                # search only historical tickets whose RCA is filled
    api_key: str | None = field(repr=False)   # if set, the API requires header X-API-Key
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Nightly sync (scheduler)
    sync_time: str = "23:30"         # HH:MM in sync_timezone
    sync_timezone: str = "Asia/Kolkata"
    sync_catch_up_on_start: bool = True
    sync_initial_since: date | None = None   # first sync with no history: tickets updated on/after this day

    @property
    def embedding_model(self) -> str:
        return self.model.hf_id

    @property
    def embedding_dim(self) -> int:
        return self.model.dim

    def with_model(self, name: str | None = None, threshold: float | None = None) -> "Settings":
        """Same settings with another model and/or threshold (used by --model / --threshold)."""
        model = resolve_model(name) if name else self.model
        if threshold is None:
            threshold = self.threshold_from_env if self.threshold_from_env is not None else model.threshold
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError(f"threshold must be between 0 and 1, got {threshold}")
        return replace(self, model=model, similarity_threshold=threshold)

    def build_jql(self) -> str:
        """JQL for all historical issues in the configured statuses created on or before the cutoff.

        `created < next day` includes the whole cutoff day. Jira evaluates the date
        in the timezone of the Jira user whose token is used.
        """
        day_after = self.jira_created_on_or_before + timedelta(days=1)
        return (
            f'project = "{self.jira_project_key}" AND status IN ({quote_list(self.jira_statuses)}) '
            f'AND created < "{day_after.isoformat()}" '
            f"ORDER BY created ASC, key ASC"
        )

    def require_jira(self) -> None:
        missing = [
            name
            for name, value in (
                ("JIRA_BASE_URL", self.jira_base_url),
                ("JIRA_EMAIL", self.jira_email),
                ("JIRA_API_TOKEN", self.jira_api_token),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "Missing Jira settings: " + ", ".join(missing) + ". Copy .env.example to .env and fill them in."
            )


def load_settings() -> Settings:
    cutoff_raw = _env("JIRA_CREATED_ON_OR_BEFORE", "2026-09-30")
    try:
        cutoff = date.fromisoformat(cutoff_raw)
    except ValueError as exc:
        raise ConfigError(f"JIRA_CREATED_ON_OR_BEFORE must be YYYY-MM-DD, got {cutoff_raw!r}") from exc

    statuses_raw = _env("JIRA_STATUSES")
    statuses = tuple(x.strip() for x in statuses_raw.split(",") if x.strip()) if statuses_raw else DEFAULT_STATUSES
    if not statuses:
        raise ConfigError("JIRA_STATUSES must list at least one status")

    page_size = _env_int("JIRA_PAGE_SIZE", 100)
    if not 1 <= page_size <= 100:
        raise ConfigError("JIRA_PAGE_SIZE must be between 1 and 100")

    base_url = _env("JIRA_BASE_URL")
    if base_url:
        base_url = base_url.rstrip("/")
        if not base_url.startswith("https://"):
            raise ConfigError("JIRA_BASE_URL must start with https://")

    model = resolve_model(_env("EMBEDDING_MODEL", DEFAULT_MODEL))
    top_k = _env_int("TOP_K", 3)
    if not 1 <= top_k <= 50:
        raise ConfigError("TOP_K must be between 1 and 50")
    sync_time = _env("SYNC_TIME", "23:30")
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", sync_time):
        raise ConfigError(f"SYNC_TIME must be HH:MM (24h), got {sync_time!r}")
    sync_tz = _env("SYNC_TIMEZONE", "Asia/Kolkata")
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(sync_tz)
    except Exception as exc:
        raise ConfigError(f"SYNC_TIMEZONE {sync_tz!r} is not a valid time zone (e.g. Asia/Kolkata)") from exc
    thr_env = _env_float("SIMILARITY_THRESHOLD", None)
    if thr_env is not None and not 0.0 <= thr_env <= 1.0:
        raise ConfigError("SIMILARITY_THRESHOLD must be between 0 and 1")

    return Settings(
        jira_base_url=base_url,
        jira_email=_env("JIRA_EMAIL"),
        jira_api_token=_env("JIRA_API_TOKEN"),
        jira_project_key=_env("JIRA_PROJECT_KEY", "CS"),
        jira_status=_env("JIRA_STATUS", "Not a bug"),
        jira_statuses=statuses,
        jira_created_on_or_before=cutoff,
        jira_product_field=_env("JIRA_PRODUCT_FIELD", "Product"),
        jira_rca_field=_env("JIRA_RCA_FIELD", "RCA"),
        jira_page_size=page_size,
        jira_timeout_seconds=_env_int("JIRA_TIMEOUT_SECONDS", 30),
        jira_max_retries=_env_int("JIRA_MAX_RETRIES", 6),
        database_url=_env("DATABASE_URL", "postgresql://notbug:notbug@localhost:5433/notbug"),
        model=model,
        similarity_threshold=thr_env if thr_env is not None else model.threshold,
        threshold_from_env=thr_env,
        embedding_device=_env("EMBEDDING_DEVICE"),
        embedding_model_path=_env("EMBEDDING_MODEL_PATH"),
        embedding_max_seq_length=_env_int("EMBEDDING_MAX_SEQ_LENGTH", 2048),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 8),
        top_k=top_k,
        require_rca=_env_bool("REQUIRE_RCA", True),
        api_key=_env("API_KEY"),
        api_host=_env("API_HOST", "0.0.0.0"),
        api_port=_env_int("API_PORT", 8000),
        sync_time=sync_time,
        sync_timezone=sync_tz,
        sync_catch_up_on_start=_env_bool("SYNC_CATCH_UP_ON_START", True),
        sync_initial_since=_env_date("SYNC_INITIAL_SINCE") or cutoff + timedelta(days=1),
    )
