import json
import pathlib

# Last-resort built-ins; config.defaults.json (repo) and config.json (local, untracked) override them.
_DEFAULTS = {
    "client": "terminal",
    "server": {"url": "", "api_key": "", "model": "", "reasoning_effort": ""},
    "compaction": {"tail_turns": 10, "trigger_pct": 80.0, "target_pct": 30.0},
    "vision": {"max_image_bytes": 4_194_304},
}


def _find_root() -> pathlib.Path:
    # cwd when it holds a config file (pip-installed runs), else the source tree.
    cwd = pathlib.Path.cwd()
    if (cwd / "config.defaults.json").exists() or (cwd / "config.json").exists():
        return cwd
    return pathlib.Path(__file__).parent.parent  # project root (this file lives in core/)


ROOT_DIR = _find_root()
CONFIG_PATH = ROOT_DIR / "config.json"

# Per-user data (log, conversations, fallback config) — never inside the package.
DATA_DIR = pathlib.Path.home() / ".selenicode"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load() -> dict:
    """Built-ins <- config.defaults.json (repo) <- ~/.selenicode/config.json <- config.json (local, wins)."""
    data = json.loads(json.dumps(_DEFAULTS))
    candidates = [ROOT_DIR / "config.defaults.json"]
    if DATA_DIR != ROOT_DIR:
        candidates.append(DATA_DIR / "config.json")
    candidates.append(ROOT_DIR / "config.json")
    for path in candidates:
        if path.exists():
            with open(path) as fh:
                user = json.load(fh)
            for key, value in user.items():
                if isinstance(value, dict) and isinstance(data.get(key), dict):
                    data[key].update(value)
                else:
                    data[key] = value
    return data


_data = _load()

CLIENT = _data["client"]
BASE_URL = _data["server"]["url"]
API_KEY = _data["server"]["api_key"]
CURRENT_MODEL = _data["server"]["model"]
# Runtime state: reasoning/thinking effort sent with chat completions ("" = server default; set by /think).
REASONING_EFFORT = _data["server"].get("reasoning_effort", "") or ""
COMPACTION_TAIL_TURNS = _data["compaction"]["tail_turns"]
COMPACTION_TRIGGER_PCT = _data["compaction"]["trigger_pct"]
COMPACTION_TARGET_PCT = _data["compaction"]["target_pct"]
# Tokens of recent conversation kept verbatim beside a summary: keep_tokens as a floor, scaled up by
# keep_pct of the context window, never above keep_max (opencode keeps 15k; big windows want more).
COMPACTION_KEEP_TOKENS = _data["compaction"].get("keep_tokens", 15_000)
COMPACTION_KEEP_PCT = _data["compaction"].get("keep_pct", 10.0)
COMPACTION_KEEP_MAX = _data["compaction"].get("keep_max", 64_000)
MAX_IMAGE_BYTES = _data["vision"]["max_image_bytes"]
# Runtime state: whether the loaded model exposes the multimodal capability (set by main at startup).
VISION_SUPPORTED = False


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


def save() -> pathlib.Path:
    """Write the effective in-memory config (including runtime changes) to disk.

    Local runs (cwd holds a config file) save next to it; otherwise the per-user
    ~/.selenicode/config.json is used."""
    _data["client"] = CLIENT
    _data["server"].update(
        {"url": BASE_URL, "api_key": API_KEY, "model": CURRENT_MODEL, "reasoning_effort": REASONING_EFFORT}
    )
    local = pathlib.Path.cwd()
    path = CONFIG_PATH if (local / "config.defaults.json").exists() or (local / "config.json").exists() else DATA_DIR / "config.json"
    with open(path, "w") as fh:
        json.dump(_data, fh, indent=4)
        fh.write("\n")
    return path
