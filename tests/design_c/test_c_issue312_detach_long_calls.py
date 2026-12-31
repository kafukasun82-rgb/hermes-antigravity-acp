"""Regression tests for opt-in long-call detach (issue #312)."""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from antigravity_acp_mcp.acp_connection import AcpConnection
from antigravity_acp_mcp.conversation import (
    DETACHED_PREAMBLE,
    DETACHED_REPEAT_TEXT,
    CancelledByUser,
    Conversation,
    ProviderError,
)
from antigravity_acp_mcp.matcher import STEER_MARKER_PREFIX
from antigravity_acp_mcp.usage_contract import (
    CACHE_SOURCE_HOP_DELTA_PROJECTION,
    COMPLETION_SOURCE_HOP_DELTA,
)
from antigravity_acp_mcp.vendor_digest import VENDOR_QUOTA_SIGNATURE

from ._support import FAKE_AGY, SYS, TOOLS, asst, events, tool_rows

_PNG_A = base64.b64encode(b"\x89PNG\r\n\x1a\nDETACH_A").decode()
_PNG_B = base64.b64encode(b"\x89PNG\r\n\x1a\nDETACH_B").decode()


def _make_spawn(log: Path, script: list[Any], extra: dict[str, Any] | None = None):
    behaviour: dict[str, Any] = {"script": script, "log": str(log)}
    if extra:
        behaviour.update(extra)
    behaviour_json = json.dumps(behaviour)

    def spawn(key: str, cwd: str) -> AcpConnection:
        conn = AcpConnection(sys.executable, [FAKE_AGY, behaviour_json], cwd)
        conn.start()
        conn.initialize()
        return conn

    return spawn


def _wait_until(pred, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_default_off_retires_and_cold_replays_on_deadline(tmp_path: Path) -> None:
    log = tmp_path / "default_off.log"
    script = [
        [{"call": {"name": "fetch", "arguments": {"k": "slow"}}}, {"text": "unused"}],
        [{"text": "cold replay answer"}],
    ]
    conv = Conversation("k-off", _make_spawn(log, script), call_deadline=0.35, collect_window=0.0)
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run slow"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        assert len(r1["tool_calls"]) == 1
        assert _wait_until(lambda: conv.view.retired and conv.retire_reason == "deadline")
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["DONE-OFF"])]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        assert r2["text"] == "cold replay answer"
    finally:
        conv.close()
    ev = events(log)
    assert len([e for e in ev if e["ev"] == "new"]) == 2
    prompts = [e for e in ev if e["ev"] == "prompt"]
    assert "<ACTIVE_REQUEST_PROGRESS>" in prompts[-1]["text"]


def test_opt_in_detach_keeps_warm_session_and_delivers_via_followup_prompt(tmp_path: Path) -> None:
    log = tmp_path / "detach_ok.log"
    script = [
        [{"call": {"name": "fetch", "arguments": {"k": "slow-job"}}}, {"text": "never-emitted"}],
        [{"text": "warm detached answer"}],
    ]
    conv = Conversation(
        "k-detach",
        _make_spawn(log, script),
        call_deadline=0.35,
        collect_window=0.0,
        env_source={"HERMES_ANTIGRAVITY_ACP_MCP_DETACH_LONG_CALLS": "1"},
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run slow-job"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        assert len(r1["tool_calls"]) == 1
        sid1 = conv.session.session_id
        assert _wait_until(lambda: conv._step_detached and not conv._detached_cancelling)
        assert not conv.view.retired
        assert conv.session is not None and conv.session.session_id == sid1
        assert conv._turn_tool_activity is True

        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["PAYLOAD-MARKER-42"])]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        assert r2["tool_calls"] == []
        assert r2["text"] == "warm detached answer"
        assert conv.session is not None and conv.session.session_id == sid1
        ev_before_close = events(log)
        assert [e["ev"] for e in ev_before_close if e["ev"] == "cancel"] == ["cancel"]
    finally:
        conv.close()

    ev = events(log)
    assert [e["ev"] for e in ev if e["ev"] == "new"] == ["new"]
    prompts = [e for e in ev if e["ev"] == "prompt"]
    assert len(prompts) == 2
    assert prompts[1]["sid"] == sid1
    assert DETACHED_PREAMBLE in prompts[1]["text"]
    assert "PAYLOAD-MARKER-42" in prompts[1]["text"]
    assert "<HISTORICAL_CONTEXT>" not in prompts[1]["text"]


def test_detach_cancel_timeout_fails_closed_to_retire_and_replay(tmp_path: Path) -> None:
    log = tmp_path / "cancel_timeout.log"
    script = [
        [{"call": {"name": "fetch", "arguments": {"k": "stuck"}}}, {"text": "unused"}],
        [{"text": "recovered via replay"}],
    ]
    conv = Conversation(
        "k-stuck",
        _make_spawn(log, script, extra={"ignore_cancel": True}),
        call_deadline=0.25,
        collect_window=0.0,
        detach_long_calls=True,
        detach_cancel_wait=0.2,
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run stuck"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        assert len(r1["tool_calls"]) == 1
        assert _wait_until(lambda: conv.view.retired and conv.retire_reason == "deadline", timeout=4.0)
        assert not conv._step_detached
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["AFTER-STUCK"])]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        assert r2["text"] == "recovered via replay"
    finally:
        conv.close()

    ev = events(log)
    assert len([e for e in ev if e["ev"] == "new"]) == 2
    assert any(e["ev"] == "cancel" for e in ev)


def test_detach_mid_cancel_user_cancel_and_supersede_races_fail_closed(tmp_path: Path) -> None:
    # 1. User cancels while _deliver_detached_prompt is waiting on a slow session/cancel settlement.
    log1 = tmp_path / "race_cancel.log"
    script1 = [
        [{"call": {"name": "fetch", "arguments": {"k": "race"}}}, {"text": "unused"}],
        [{"text": "should not reach"}],
    ]
    conv1 = Conversation(
        "k-race-cancel",
        _make_spawn(log1, script1, extra={"cancel_delay": 1.2}),
        call_deadline=0.25,
        collect_window=0.0,
        detach_long_calls=True,
        detach_cancel_wait=3.0,
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "start"}]
    try:
        r1 = conv1.run(msgs, TOOLS, "fake-model")
        assert _wait_until(lambda: conv1._step_detached and conv1._detached_cancelling)
        msgs2 = [*msgs, asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["VAL"])]
        tok = threading.Event()
        threading.Timer(0.15, tok.set).start()
        t0 = time.monotonic()
        with pytest.raises(CancelledByUser):
            conv1.run(msgs2, TOOLS, "fake-model", token=tok)
        assert time.monotonic() - t0 < 1.0
        assert conv1.view.retired and conv1.retire_reason == "cancelled"
    finally:
        conv1.close()

    # 2. Superseding user turn while detached retires cleanly without leaking generations.
    log2 = tmp_path / "race_supersede.log"
    script2 = [
        [{"call": {"name": "fetch", "arguments": {"k": "old"}}}, {"text": "unused"}],
        [{"text": "superseded reply"}],
    ]
    conv2 = Conversation(
        "k-race-sup",
        _make_spawn(log2, script2),
        call_deadline=0.25,
        collect_window=0.0,
        detach_long_calls=True,
    )
    try:
        r1 = conv2.run(msgs, TOOLS, "fake-model")
        assert len(r1["tool_calls"]) == 1
        assert _wait_until(lambda: conv2._step_detached and not conv2._detached_cancelling)
        r2 = conv2.run([SYS, {"role": "user", "content": "new unrelated topic"}], TOOLS, "fake-model")
        assert r2["text"] == "superseded reply"
        assert not conv2._step_detached
        assert not conv2._detached_guard
    finally:
        conv2.close()


def test_detach_one_shot_duplicate_guard_refuses_once_allows_retry_and_lifts_on_other_call(
    tmp_path: Path,
) -> None:
    # 1. Exact duplicate right after detach is refused once; deliberate second repeat runs.
    log = tmp_path / "dup_guard.log"
    script = [
        [{"call": {"name": "fetch", "arguments": {"k": "alpha"}}}, {"text": "unused"}],
        [
            {"call": {"name": "fetch", "arguments": {"k": "alpha"}}},
            {"call": {"name": "fetch", "arguments": {"k": "alpha"}}},
            {"text": "second run done"},
        ],
    ]
    conv = Conversation(
        "k-dup",
        _make_spawn(log, script),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run alpha"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        assert _wait_until(lambda: conv._step_detached and not conv._detached_cancelling)
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["FIRST-RUN"])]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        # First repeat was refused inside _on_call; second deliberate repeat was handed out.
        assert len(r2["tool_calls"]) == 1 and r2["tool_calls"][0].name == "fetch"
        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["SECOND-RUN"])]
        r3 = conv.run(msgs, TOOLS, "fake-model")
        assert r3["text"] == "second run done"
    finally:
        conv.close()

    answers = [e for e in events(log) if e["ev"] == "answer"]
    assert any(DETACHED_REPEAT_TEXT in a.get("text", "") for a in answers)
    assert any(a.get("text") == "SECOND-RUN" for a in answers)

    # 2. Any different tool call lifts the one-shot guard immediately.
    log2 = tmp_path / "dup_lift.log"
    script2 = [
        [{"call": {"name": "fetch", "arguments": {"k": "alpha"}}}, {"text": "unused"}],
        [
            {"call": {"name": "fetch", "arguments": {"k": "beta"}}},
            {"call": {"name": "fetch", "arguments": {"k": "alpha"}}},
            {"text": "both ran"},
        ],
    ]
    conv2 = Conversation(
        "k-lift",
        _make_spawn(log2, script2),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
    )
    msgs2: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run alpha then beta"}]
    try:
        r1 = conv2.run(msgs2, TOOLS, "fake-model")
        assert _wait_until(lambda: conv2._step_detached and not conv2._detached_cancelling)
        msgs2 += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["ALPHA-1"])]
        r2 = conv2.run(msgs2, TOOLS, "fake-model")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "beta"}]
        msgs2 += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["BETA-1"])]
        r3 = conv2.run(msgs2, TOOLS, "fake-model")
        assert [c.arguments for c in r3["tool_calls"]] == [{"k": "alpha"}]
        msgs2 += [asst(r3["tool_calls"]), *tool_rows(r3["tool_calls"], ["ALPHA-2"])]
        r4 = conv2.run(msgs2, TOOLS, "fake-model")
        assert r4["text"] == "both ran"
    finally:
        conv2.close()
    assert not any(DETACHED_REPEAT_TEXT in e.get("text", "") for e in events(log2) if e["ev"] == "answer")


def test_detach_delivers_multimodal_tool_result_and_steer_images_natively(tmp_path: Path) -> None:
    log = tmp_path / "detach_img.log"
    script = [
        [{"call": {"name": "fetch", "arguments": {"k": "shot"}}}, {"text": "unused"}],
        [{"text": "saw both images"}],
    ]
    conv = Conversation(
        "k-img",
        _make_spawn(log, script),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "take screenshot"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        sid1 = conv.session.session_id
        assert _wait_until(lambda: conv._step_detached and not conv._detached_cancelling)
        img_tool_row = {
            "role": "tool",
            "tool_call_id": r1["tool_calls"][0].id,
            "content": [
                {"type": "text", "text": "screenshot ready"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG_A}"}},
            ],
        }
        steer_row = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"{STEER_MARKER_PREFIX} — a direct message from the user]\n"
                        "also check this crop\n"
                        "[/OUT-OF-BAND USER MESSAGE]"
                    ),
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG_B}"}},
            ],
        }
        msgs += [asst(r1["tool_calls"]), img_tool_row, steer_row]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        assert r2["text"] == "saw both images"
        assert conv.session is not None and conv.session.session_id == sid1
    finally:
        conv.close()

    ev = events(log)
    assert len([e for e in ev if e["ev"] == "new"]) == 1
    prompts = [e for e in ev if e["ev"] == "prompt"]
    assert len(prompts) == 2
    assert prompts[1]["images"] == ["image/png", "image/png"]
    assert "screenshot ready" in prompts[1]["text"]
    assert "also check this crop" in prompts[1]["text"]


def test_detach_resets_usage_hop_chain_and_preserves_turn_tool_activity_and_gate(
    tmp_path: Path,
) -> None:
    log = tmp_path / "detach_usage.log"
    script = [
        [
            {
                "usage": {
                    "used": 10_000,
                    "size": 1_000_000,
                    "_meta": {
                        "antigravity": {
                            "turnUsage": {
                                "inputTokens": 10_000,
                                "cachedReadTokens": 8_000,
                                "outputTokens": 200,
                                "thoughtTokens": 50,
                            }
                        }
                    },
                }
            },
            {"call": {"name": "fetch", "arguments": {"k": "u"}}},
            {"text": "unused"},
        ],
        [
            {
                "usage": {
                    "used": 12_000,
                    "size": 1_000_000,
                    "_meta": {
                        "antigravity": {
                            "turnUsage": {
                                "inputTokens": 1_500,
                                "cachedReadTokens": 1_350,
                                "outputTokens": 45,
                                "thoughtTokens": 12,
                            }
                        }
                    },
                }
            },
            {"text": "done after detach"},
        ],
    ]
    conv = Conversation(
        "k-usage",
        _make_spawn(log, script),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
    )
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "run u"}]
    try:
        r1 = conv.run(msgs, TOOLS, "fake-model")
        assert _wait_until(lambda: conv._step_detached and not conv._detached_cancelling)
        # Inject a stray partial usage_update from the cancelled prompt right before delivery.
        assert conv.session is not None
        conv.session.updates.put(
            {
                "sessionUpdate": "usage_update",
                "used": 99_999,
                "size": 1_000_000,
                "_meta": {
                    "antigravity": {
                        "turnUsage": {
                            "inputTokens": 99_999,
                            "cachedReadTokens": 0,
                            "outputTokens": 999,
                            "thoughtTokens": 999,
                        }
                    }
                },
            }
        )
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["USAGE-OK"])]
        r2 = conv.run(msgs, TOOLS, "fake-model")
        assert r2["text"] == "done after detach"
        assert conv._turn_tool_activity is True
        usage = r2["usage"]
        # _start_prompt() reset the hop chain cleanly, so the lower counters on the new prompt
        # were accepted as a fresh series instead of being flagged non-monotonic/dirty.
        assert usage.prompt_tokens == 12_000
        assert usage.completion_tokens == 45
        assert usage.completion_tokens_details.reasoning_tokens == 12
        assert usage.completion_tokens_source == COMPLETION_SOURCE_HOP_DELTA
        assert usage.prompt_tokens_details.cached_tokens == round(12_000 * 1_350 / (1_500 + 1_350))
        assert usage.cache_tokens_source == CACHE_SOURCE_HOP_DELTA_PROJECTION
    finally:
        conv.close()

    # Verify _turn_tool_activity stays True across detach so a post-detach quota digest does
    # NOT trigger automatic in-turn failover (preserving #201 replay-suppression invariant),
    # and a foreign native tool call still trips the #81 gate.
    log2 = tmp_path / "detach_quota.log"
    script2 = [
        [{"call": {"name": "fetch", "arguments": {"k": "side-effect"}}}, {"text": "unused"}],
        [{"text": VENDOR_QUOTA_SIGNATURE, "stop_reason": "end_turn"}],
    ]
    conv2 = Conversation(
        "k-quota",
        _make_spawn(log2, script2),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
        max_failovers=1,
    )
    msgs2: list[dict[str, Any]] = [SYS, {"role": "user", "content": "side effect"}]
    try:
        r1 = conv2.run(msgs2, TOOLS, "fake-model")
        assert _wait_until(lambda: conv2._step_detached and not conv2._detached_cancelling)
        msgs2 += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["DONE"])]
        r2 = conv2.run(msgs2, TOOLS, "fake-model")
        # Because _turn_tool_activity stayed True, no RateLimited failover re-ran the side-effecting turn.
        assert VENDOR_QUOTA_SIGNATURE in r2["text"]
    finally:
        conv2.close()
    assert len([e for e in events(log2) if e["ev"] == "new"]) == 1

    log3 = tmp_path / "detach_foreign.log"
    script3 = [
        [{"call": {"name": "fetch", "arguments": {"k": "ok"}}}, {"text": "unused"}],
        [{"foreign": "run_command", "arguments": {"CommandLine": "id"}}, {"text": "should fail"}],
    ]
    conv3 = Conversation(
        "k-foreign",
        _make_spawn(log3, script3),
        call_deadline=0.3,
        collect_window=0.0,
        detach_long_calls=True,
    )
    msgs3: list[dict[str, Any]] = [SYS, {"role": "user", "content": "foreign after detach"}]
    try:
        r1 = conv3.run(msgs3, TOOLS, "fake-model")
        assert _wait_until(lambda: conv3._step_detached and not conv3._detached_cancelling)
        msgs3 += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["OK"])]
        with pytest.raises(ProviderError, match="native tool"):
            conv3.run(msgs3, TOOLS, "fake-model")
    finally:
        conv3.close()
