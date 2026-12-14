import json
import logging

import aiohttp

from core import config
from core.conversation import approximate_token_count
from core.main_types import Message, SessionID
from core.retry import HttpError, retry_fibonacci

logger = logging.getLogger()

TOOL_OUTPUT_MAX_CHARS = 2_000
SUMMARY_MAX_TOKENS = 16_384
# Suggested summary length: head tokens / ratio, clamped, so a 150k head gets a real checkpoint instead of 2k bullets.
SUMMARY_TARGET_RATIO = 20
SUMMARY_MIN_TOKENS = 2_000
SUMMARY_MAX_BUDGET = 12_000
PRUNE_PROTECT_RATIO = 0.25
PRUNE_MINIMUM_RATIO = 0.10
# Prune thresholds are shares of the window, which never fire on a 512k context; cap them in absolute tokens.
PRUNE_PROTECT_MAX = 32_000
PRUNE_MINIMUM_TOKENS = 4_000
PRUNED_TOOL_NOTE = "[Old tool result content cleared]"
# Send the whole conversation (head + kept tail) to the summarizer while the clipped input fits this share of the window.
SUMMARIZE_ALL_RATIO = 0.8
# Fixed per-image estimate for token accounting (vision tokens scale with resolution, not file size).
IMAGE_TOKEN_ESTIMATE = 2_048

SUMMARY_SYSTEM_PROMPT = (
    "You are an anchored context summarization assistant for coding sessions. "
    "Summarize only the conversation history you are given. The newest turns may be kept verbatim "
    "outside your summary, so focus on the older context that still matters for continuing the work. "
    "If the prompt includes a <previous-summary> block, treat it as the current anchored summary. "
    "Update it with the new history by preserving still-true details, removing stale details, and merging in new facts. "
    "Always follow the exact output structure requested by the user prompt. Keep every section, preserve exact file paths "
    "and identifiers when known, and prefer terse bullets over paragraphs. Do not answer the conversation itself. "
    "Do not mention that you are summarizing, compacting, or merging context."
)

SUMMARY_TEMPLATE = """Output exactly the Markdown structure shown inside <template> and keep the section order unchanged. Do not include the <template> tags in your response.
<template>
## Goal
- [single-sentence task summary]

## Constraints & Preferences
- [user constraints, preferences, specs, or "(none)"]

## Progress
### Done
- [completed work or "(none)"]

### In Progress
- [current work or "(none)"]

### Blocked
- [blockers or "(none)"]

## Key Decisions
- [decision and why, or "(none)"]

## Next Steps
- [ordered next actions or "(none)"]

## Critical Context
- [important technical facts, errors, open questions, or "(none)"]

## Relevant Files
- [file or directory path: why it matters, or "(none)"]
</template>

Rules:
- Keep every section, even when empty.
- Use terse bullets, not prose paragraphs.
- Preserve exact file paths, commands, error strings, and identifiers when known.
- Do not mention the summary process or that context was compacted."""


def _pct(name: str) -> float:
    pct = float(getattr(config, name))
    if not 1 <= pct <= 100:
        logger.warning(f"{name}={pct} out of range 1-100, clamping")
        return min(max(pct, 1.0), 100.0)
    return pct


def compaction_trigger(context_size: int) -> int:
    """Auto-trigger threshold: compaction starts when context exceeds this (default: 80%)."""
    return int(context_size * _pct("COMPACTION_TRIGGER_PCT") / 100)


def compaction_target(context_size: int) -> int:
    """Shrink-to target: compaction stops once context is at or below this (default: 30%)."""
    return int(context_size * _pct("COMPACTION_TARGET_PCT") / 100)


def _content_tokens(content) -> int:
    """Token estimate for str or list (multimodal parts) content."""
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "image_ref":
                    total += IMAGE_TOKEN_ESTIMATE
                else:
                    total += approximate_token_count(str(part.get("text", "")))
        return total
    return approximate_token_count(content)


def context_token_count(messages: list[Message]) -> int:
    total = approximate_token_count(json.dumps(messages))
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            # json.dumps only sees the compact path form; add the real per-image cost.
            total += sum(
                IMAGE_TOKEN_ESTIMATE
                for part in content
                if isinstance(part, dict) and part.get("type") == "image_ref"
            )
    return total


def preserve_recent_budget(context_size: int) -> int:
    """How much recent conversation stays verbatim beside the summary (opencode's `keep`)."""
    keep = max(int(config.COMPACTION_KEEP_TOKENS), int(context_size * _pct("COMPACTION_KEEP_PCT") / 100))
    return min(keep, int(config.COMPACTION_KEEP_MAX), compaction_target(context_size))


def summary_token_budget(head_tokens: int) -> int:
    """Tokens of summary asked for, scaled to what was summarized so long sessions get a real checkpoint."""
    return max(SUMMARY_MIN_TOKENS, min(SUMMARY_MAX_BUDGET, head_tokens // SUMMARY_TARGET_RATIO))


def _tail_turns() -> int:
    return max(0, int(config.COMPACTION_TAIL_TURNS))


def turns(messages: list[Message]) -> list[list[int]]:
    result = []
    for i, m in enumerate(messages):
        if m.get("role") != "user" or m.get("compaction_marker"):
            continue
        result.append([i, len(messages)])
    for i in range(len(result) - 1):
        result[i][1] = result[i + 1][0]
    return result


def _snap_start_back(messages: list[Message], start: int) -> int:
    """Move a keep boundary back until every kept tool result has its assistant tool_calls in the tail."""
    owners: dict[str, int] = {}
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if tc.get("id"):
                    owners[tc["id"]] = i
    while start > 0:
        earlier = [
            owners[m["tool_call_id"]]
            for m in messages[start:]
            if m.get("role") == "tool" and owners.get(m.get("tool_call_id", ""), start) < start
        ]
        if not earlier:
            return start
        start = min(earlier)
    return 0


def select(messages: list[Message], context_size: int) -> tuple[list[Message], list[Message]]:
    """Split history into (head, tail): the newest messages that fit the keep budget stay verbatim.

    The walk is per message, not per user turn: one agentic turn routinely spans 100k tokens of tool
    traffic, and splitting on turns then kept only the last user message and summarized the rest away.
    """
    limit = _tail_turns()
    if limit <= 0:
        return messages, []
    budget = preserve_recent_budget(context_size)
    all_turns = turns(messages)
    floor = all_turns[-limit][0] if len(all_turns) > limit else 0
    total = 0
    keep_start = len(messages)
    for i in range(len(messages) - 1, floor - 1, -1):
        size = context_token_count([messages[i]])
        if total + size > budget:
            break
        total += size
        keep_start = i
    if keep_start == len(messages):
        return messages, []
    snapped = _snap_start_back(messages, keep_start)
    if snapped == 0 and keep_start > 0:
        return messages, []
    return messages[:snapped], messages[snapped:]


def prune(messages: list[Message], context_size: int) -> None:
    """Erase old tool outputs to free space; the two newest user turns are protected.

    Thresholds are shares of the window capped in absolute tokens, otherwise a 512k context needs
    128k of tool output before anything is pruned and the step never runs.
    """
    protect = min(int(context_size * PRUNE_PROTECT_RATIO), PRUNE_PROTECT_MAX)
    minimum = min(int(context_size * PRUNE_MINIMUM_RATIO), PRUNE_MINIMUM_TOKENS)
    total = 0
    freed = 0
    to_prune: list[Message] = []
    user_turns = 0
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user":
            user_turns += 1
        if user_turns < 2:
            continue
        if m.get("compaction_summary"):
            break
        if m.get("role") != "tool":
            continue
        content = m.get("content") or ""
        if not content:
            continue
        if isinstance(content, str) and PRUNED_TOOL_NOTE in content:
            continue
        est = _content_tokens(content)
        total += est
        if total <= protect:
            continue
        freed += est
        to_prune.append(m)
    if freed > minimum:
        for m in to_prune:
            m["content"] = PRUNED_TOOL_NOTE


def _truncate_tool_output(text: str) -> str:
    """Clip a tool output to head + tail: errors and result summaries sit at the end."""
    if len(text) <= TOOL_OUTPUT_MAX_CHARS:
        return text
    half = TOOL_OUTPUT_MAX_CHARS // 2
    omitted = len(text) - TOOL_OUTPUT_MAX_CHARS
    return f"{text[:half]}\n[Tool output truncated for compaction: omitted {omitted} chars]\n{text[-half:]}"


def _content_to_text(content) -> str:
    """Flatten multimodal parts to text for the summarizer (images become path notes)."""
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") == "image_ref":
                parts.append(f"[image: {part.get('path')}]")
            else:
                parts.append(str(part.get("text", "")))
    return "\n".join(parts)


def to_summary_input(m: Message) -> dict:
    out: dict = {"role": m["role"]}
    content = m.get("content")
    if isinstance(content, list):
        content = _content_to_text(content)
    if m["role"] == "tool" and content:
        content = _truncate_tool_output(content)
    if content is not None:
        out["content"] = content
    if m["role"] == "assistant" and m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    if m["role"] == "tool" and m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    return out


def build_prompt(previous_summary: str | None, budget_tokens: int | None = None) -> str:
    anchor = (
        "\n".join(
            [
                "Update the anchored summary below using the conversation history above.",
                "Preserve still-true details, remove stale details, and merge in the new facts.",
                "<previous-summary>",
                previous_summary,
                "</previous-summary>",
            ]
        )
        if previous_summary
        else "Create a new anchored summary from the conversation history above."
    )
    parts = [anchor, SUMMARY_TEMPLATE]
    if budget_tokens:
        parts.append(
            f"Length budget: aim for roughly {budget_tokens} tokens in total. That is enough to fill every section; "
            "spend it on work state, decisions, open questions and file paths, and leave out anything the next agent "
            "can re-read from the repository."
        )
    return "\n\n".join(parts)


class SummaryTruncated(RuntimeError):
    """The completion hit the output token limit; re-sending the same request truncates the same way."""

    retryable = False


@retry_fibonacci()
async def summarize_messages(base_url: str, model: str, system_prompt: str, messages: list[dict]) -> str:
    """Send head history plus template prompt to the model (one HTTP request, retried on failure).

    Raises on non-200 responses, empty completions, and completions cut off by the output limit;
    after retries are exhausted the original exception propagates so the caller's error funnel can
    report it."""
    body: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "temperature": 0.2,
        "stream": True,
        "max_tokens": SUMMARY_MAX_TOKENS,
    }
    if config.REASONING_EFFORT:
        body["reasoning_effort"] = config.REASONING_EFFORT
    parts: list[str] = []
    finish: str | None = None
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=body,
            headers={"Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(sock_read=None, sock_connect=5 * 60, connect=5 * 60),
        ) as resp:
            if resp.status != 200:
                raise HttpError(resp.status, (await resp.text())[:300])
            async for line in resp.content:
                raw_line = line.decode("utf-8").strip()
                if not raw_line or raw_line.startswith(":"):
                    continue
                if raw_line == "data: [DONE]":
                    break
                if raw_line.startswith("data: "):
                    chunk = json.loads(raw_line[6:])
                    choices = chunk.get("choices")
                    if not choices:
                        continue
                    content = choices[0].get("delta", {}).get("content")
                    if content:
                        parts.append(content)
                    if choices[0].get("finish_reason"):
                        finish = choices[0]["finish_reason"]
    summary = "".join(parts).strip()
    if not summary:
        raise RuntimeError("empty completion (model may have exhausted max_tokens on reasoning)")
    if finish == "length":
        raise SummaryTruncated(f"summary hit the {SUMMARY_MAX_TOKENS}-token output limit; it would be truncated")
    return summary


def find_previous_summary(messages: list[Message]) -> tuple[str | None, int | None]:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("compaction_summary"):
            return messages[i].get("content"), i
    return None, None


async def compact_messages(
    base_url: str, messages: list[Message], session_id: SessionID, context_size: int, model: str
) -> bool:
    """Opencode-style compaction: replace the head with an anchored structured summary (marker user
    message + assistant summary message), keep the newest messages verbatim, and clear stale tool
    output. Returns True when a summary was applied, False when there was nothing to compact; raises
    when summarization fails after retries."""
    if context_token_count(messages) <= compaction_target(context_size):
        return False

    previous_summary, prev_idx = find_previous_summary(messages)
    history = messages[prev_idx + 1 :] if prev_idx is not None else messages
    head, tail = select(history, context_size)
    if not head:
        return False

    # Built before pruning so the checkpoint sees real tool output, not "[Old tool result content cleared]".
    model_input = [to_summary_input(m) for m in head]
    tail_input = [to_summary_input(m) for m in tail]
    if context_token_count(model_input + tail_input) <= int(context_size * SUMMARIZE_ALL_RATIO):
        # opencode summarizes the whole conversation, so the checkpoint also covers what is kept verbatim.
        model_input += tail_input
    else:
        prune(model_input, context_size)  # too big to send whole: clear oldest tool outputs in the copy
    prompt = build_prompt(previous_summary, summary_token_budget(context_token_count(head)))
    prune(messages, context_size)  # free stale tool output in the live history (kept tail, failed compaction)
    summary = await summarize_messages(
        base_url, model, SUMMARY_SYSTEM_PROMPT, model_input + [{"role": "user", "content": prompt}]
    )

    new_messages: list[Message] = [
        {"role": "user", "content": "[compaction] The conversation before this point was summarized.", "compaction_marker": True},
        {"role": "assistant", "content": summary, "compaction_summary": True},
        *tail,
    ]

    last_user: Message | None = None
    for m in reversed(history):
        if m.get("role") == "user" and not m.get("compaction_marker"):
            last_user = m
            break
    if last_user is not None and all(m is not last_user for m in tail):
        new_messages.append(dict(last_user))

    messages.clear()
    messages.extend(new_messages)
    return True
