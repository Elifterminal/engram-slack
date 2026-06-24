"""Engram Slack bot — Socket Mode, local-only cognition.

A Slack Bolt app that gives a Slack workspace a persistent, consolidating
memory using the Engram engine (vector store + temporal KG + forgetting) and a
LOCAL Ollama model (qwen2.5:3b) for cognition. No external/cloud AI API, no card,
no inbound URL — everything runs on your box behind Socket Mode.

Two flows:

* **Ingest** — every human message in a channel the bot is in (and every DM) is
  fed to ``Engram.observe(text, speaker=<user>)`` so durable facts get
  consolidated into long-term memory. Bot messages, edits, joins/leaves, and
  the bot's own output are skipped.
* **Answer** — an ``@Engram <question>`` mention, or a DM that looks like a
  question, runs ``Engram.recall(query)`` and phrases the recalled memory into a
  concise reply with the local model, posted in-thread.

Tokens are NEVER hardcoded. They load (in order) from environment variables,
then, optionally, from a local JSON accounts file pointed to by
``ENGRAM_ACCOUNTS_FILE`` (an entry whose ``site`` is ``slack_engram``). Memory
is disk-backed under ``~/.engram/`` so it survives restarts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

# Engram is importable when this file's directory is on sys.path (it lives next
# to the `engram/` package). Make that robust regardless of cwd.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from engram.llm.local_provider import DEFAULT_HOST, DEFAULT_MODEL, LocalProvider
from engram.memory import Engram

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

_LOG_PATH = os.environ.get("ENGRAM_SLACK_LOG", str(_HERE / "slack_app.log"))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_LOG_PATH),
    ],
)
log = logging.getLogger("engram.slack")

# --- configuration / token loading --------------------------------------- #

# Optional local JSON accounts file (env-pointed). Tokens still load from env
# first; this is only a convenience fallback for local dev. Never committed.
ACCOUNTS_PATH = Path(os.environ["ENGRAM_ACCOUNTS_FILE"]).expanduser() if os.environ.get(
    "ENGRAM_ACCOUNTS_FILE"
) else None
STORE_PATH = os.environ.get(
    "ENGRAM_STORE_PATH", str(Path.home() / ".engram" / "store.db")
)
GRAPH_PATH = os.environ.get(
    "ENGRAM_GRAPH_PATH", str(Path.home() / ".engram" / "graph.db")
)


def _load_slack_tokens() -> dict[str, str]:
    """Resolve Slack tokens from env first, then an optional accounts file.

    Returns a dict with ``bot_token`` and ``app_token``. Raises a clear error if
    either is missing so the bot fails fast instead of half-connecting.
    """
    bot = os.environ.get("SLACK_BOT_TOKEN")
    app = os.environ.get("SLACK_APP_TOKEN")

    if not (bot and app) and ACCOUNTS_PATH is not None and ACCOUNTS_PATH.exists():
        try:
            data = json.loads(ACCOUNTS_PATH.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"could not read {ACCOUNTS_PATH}: {exc}") from exc
        entry = _find_slack_entry(data)
        if entry:
            bot = bot or entry.get("bot_token_xoxb")
            app = app or entry.get("app_level_token_xapp")

    missing = [
        n for n, v in (("bot_token (xoxb-)", bot), ("app_token (xapp-)", app))
        if not v
    ]
    if missing:
        raise RuntimeError(
            "missing Slack credentials: "
            + ", ".join(missing)
            + ". Set SLACK_BOT_TOKEN / SLACK_APP_TOKEN (see env.example), or "
            + "point ENGRAM_ACCOUNTS_FILE at a JSON file with a 'slack_engram' "
            + "entry."
        )
    return {"bot_token": bot, "app_token": app}  # type: ignore[return-value]


def _find_slack_entry(data: object) -> Optional[dict]:
    """Locate the slack_engram account entry in the accounts file."""
    accounts = data.get("accounts") if isinstance(data, dict) else None
    if isinstance(accounts, list):
        for item in accounts:
            if isinstance(item, dict) and item.get("site") == "slack_engram":
                return item
    # Fallback: a flat {"slack_engram": {...}} shape.
    if isinstance(data, dict) and isinstance(data.get("slack_engram"), dict):
        return data["slack_engram"]
    return None


# --- the memory engine (disk-backed, persistent) -------------------------- #

Path(STORE_PATH).parent.mkdir(parents=True, exist_ok=True)
provider = LocalProvider()
mem = Engram(provider=provider, store_path=STORE_PATH, graph_path=GRAPH_PATH)
# observe()/recall() touch the same sqlite-backed store + graph; serialize them
# so concurrent Slack events don't race on the connection.
_mem_lock = threading.Lock()

log.info(
    "Engram ready: provider=%s store=%s graph=%s",
    provider.name(),
    STORE_PATH,
    GRAPH_PATH,
)

# --- local model: warm-up + natural-language answer ----------------------- #

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")
MODEL = os.environ.get("ENGRAM_MODEL", DEFAULT_MODEL)

_ANSWER_SYSTEM = (
    "You are Engram, a team-memory assistant in Slack. Answer the user's "
    "question using ONLY the remembered context provided. Be concise (1-3 "
    "sentences), plain, and direct. If the context doesn't contain the answer, "
    "say you don't have that in memory yet. Do not invent facts."
)


def warm_model() -> None:
    """Fire a tiny generate so the model is loaded before the first real query."""
    try:
        _ollama_generate("You are a warm-up probe.", "Reply with 'ok'.", timeout=120)
        log.info("local model warmed: %s @ %s", MODEL, OLLAMA_HOST)
    except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
        log.warning("model warm-up failed (non-fatal): %s", exc)


def _ollama_generate(system: str, prompt: str, *, timeout: float = 60.0) -> Optional[str]:
    """POST to the local Ollama /api/generate endpoint. Returns text or None."""
    payload = {
        "model": MODEL,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",  # keep the model warm between queries
        "options": {"temperature": 0.1, "num_predict": 256},
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    text = obj.get("response")
    return text.strip() if isinstance(text, str) and text.strip() else None


def compose_answer(query: str, context: str) -> str:
    """Phrase recalled memory into a concise reply via the local model.

    Falls back to returning the raw recalled context if the model is
    unavailable, so the bot always answers with *something* grounded in memory.
    """
    context = (context or "").strip()
    if not context:
        return (
            "I don't have anything in memory about that yet. Mention me with a "
            "fact and I'll remember it."
        )
    prompt = f"Remembered context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    answer = _ollama_generate(_ANSWER_SYSTEM, prompt, timeout=60)
    if answer:
        return answer
    # Model unavailable: hand back the grounded context rather than nothing.
    return f"From memory:\n{context}"


# --- Slack wiring --------------------------------------------------------- #

_tokens = _load_slack_tokens()
app = App(token=_tokens["bot_token"])

# Resolve our own bot user id so we can ignore our own messages and strip the
# mention from queries. Looked up once at startup.
try:
    _auth = app.client.auth_test()
    BOT_USER_ID = _auth["user_id"]
    log.info("authed as bot user %s on team %s", BOT_USER_ID, _auth.get("team"))
except Exception as exc:  # noqa: BLE001
    BOT_USER_ID = None
    log.warning("auth_test failed at startup: %s", exc)

_MENTION_RE = re.compile(r"<@[A-Z0-9]+>")
_QUESTION_HINTS = (
    "?", "what", "who", "when", "where", "why", "how", "which", "did we",
    "do we", "catch me up", "remind", "recall", "tell me",
)


def _strip_mentions(text: str) -> str:
    return _MENTION_RE.sub("", text or "").strip()


def _looks_like_question(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _QUESTION_HINTS)


def _ingest(text: str, *, speaker: str) -> None:
    """Feed one human message into long-term memory (consolidation)."""
    text = (text or "").strip()
    if not text:
        return
    try:
        with _mem_lock:
            result = mem.observe(text, speaker=speaker)
        if result is not None:
            log.info("observed from %s: %r", speaker, text[:80])
    except Exception as exc:  # noqa: BLE001 - never crash the event loop on ingest
        log.exception("ingest failed: %s", exc)


def _answer(query: str) -> str:
    """Recall memory for a query and compose a grounded answer."""
    query = query.strip()
    if not query:
        return "Ask me about something the team has discussed and I'll recall it."
    try:
        with _mem_lock:
            recall = mem.recall(query)
        return compose_answer(query, recall.context)
    except Exception as exc:  # noqa: BLE001
        log.exception("recall failed: %s", exc)
        return "Something went wrong reaching memory. Check the bot logs."


@app.event("app_mention")
def on_app_mention(event, say, logger):  # noqa: ANN001
    """@Engram <question> -> recall + grounded answer, in-thread."""
    text = _strip_mentions(event.get("text", ""))
    thread_ts = event.get("thread_ts") or event.get("ts")
    # A bare mention with a declarative fact should also be remembered.
    if text and not _looks_like_question(text):
        _ingest(text, speaker=event.get("user", "user"))
    answer = _answer(text)
    say(text=answer, thread_ts=thread_ts)


@app.event("message")
def on_message(event, say, logger):  # noqa: ANN001
    """Channel + DM messages: ingest everything human; answer DM questions."""
    subtype = event.get("subtype")
    # Skip edits, joins/leaves, bot messages, and our own output.
    if subtype is not None:
        return
    if event.get("bot_id"):
        return
    user = event.get("user")
    if user is None or user == BOT_USER_ID:
        return
    text = event.get("text", "")
    if not text.strip():
        return

    # app_mention events also arrive here as a message; let the dedicated
    # handler answer those so we don't double-reply.
    if BOT_USER_ID and f"<@{BOT_USER_ID}>" in text:
        # Still ingest non-question content was handled in on_app_mention.
        return

    channel_type = event.get("channel_type")
    is_dm = channel_type == "im"

    # Always ingest the message into memory.
    _ingest(text, speaker=user)

    # In a DM, a question gets a direct answer (no mention needed).
    if is_dm and _looks_like_question(text):
        thread_ts = event.get("thread_ts") or event.get("ts")
        say(text=_answer(_strip_mentions(text)), thread_ts=thread_ts)


def main() -> None:
    # Warm the model in the background so the first query isn't cold.
    threading.Thread(target=warm_model, daemon=True).start()
    log.info("starting Socket Mode handler...")
    handler = SocketModeHandler(app, _tokens["app_token"])
    handler.start()


if __name__ == "__main__":
    main()
