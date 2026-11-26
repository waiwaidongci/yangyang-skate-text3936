import asyncio
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.domain.deletion_probe import (  # noqa: E402
    Journal,
    investigate,
    investigate_async,
    iter_combinations,
)

TEXT = "0123456789"
SEGMENTS = [(index, index + 1) for index in range(10)]


def judge_remove_2_and_7(message: str) -> str:
    return "changed" if "2" not in message and "7" not in message else "base"


def test_minimum_count_and_position_tie():
    def judge(message: str) -> str:
        changed = ("2" not in message and "7" not in message) or (
            "2" not in message and "5" not in message
        )
        return "changed" if changed else "base"

    result = investigate(TEXT, SEGMENTS, judge, baseline="base")
    assert result["status"] == "reassignment_found"
    assert result["deletion_count"] == 2
    assert result["spans"] == [[2, 3], [5, 6]]


def test_overlapping_spans_are_not_legal_group():
    combos = list(iter_combinations([(0, 3), (1, 4), (5, 6)], TEXT))
    pairs = [combo for combo in combos if combo.deletion_count == 2]
    assert all(combo.spans != ((0, 3), (1, 4)) for combo in pairs)
    assert ((0, 3), (5, 6)) in [combo.spans for combo in pairs]


def test_budget_pending_then_resume_skips_recorded():
    state = {}
    calls = []

    def counting_judge(message):
        calls.append(message)
        return judge_remove_2_and_7(message)

    first = investigate(TEXT, SEGMENTS, counting_judge, baseline="base",
                        trial_limit=3, checkpoint=state)
    assert first["status"] == "pending_continuation"
    assert first["pending_continuation"] is True
    assert first["trial_count"] == 3
    assert len(calls) == 3

    calls.clear()
    second = investigate(TEXT, SEGMENTS, counting_judge, baseline="base",
                         trial_limit=100, checkpoint=state)
    assert second["status"] == "reassignment_found"
    assert second["spans"] == [[2, 3], [7, 8]]
    assert second["skipped_count"] >= 3
    assert len(calls) == second["trial_count"]


def test_exhaustive_no_reassignment_note():
    result = investigate("abc", [(0, 1), (1, 2), (2, 3)], lambda _message: "same",
                         baseline="same", trial_limit=10)
    assert result["status"] == "no_reassignment"
    assert result["no_reassignment"] is True
    assert "无改派" in result["state"]


def test_old_fence_cannot_overwrite_new_progress():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "progress.json"
        journal = Journal(path=path)
        old = journal.begin("old")
        new = journal.begin("new")

        assert journal.record_trial("2:3", {"changed": False}, fence=new).accepted
        stale = journal.record_trial("2:3", {"changed": True}, fence=old)
        assert not stale.accepted and stale.stale
        duplicate = journal.record_trial("2:3", {"changed": True}, fence=new)
        assert not duplicate.accepted and duplicate.duplicate

        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["trials"]["2:3"]["changed"] is False


def test_concurrency_waits_for_earlier_better_combo():
    order = []
    lock = threading.Lock()

    def judge(message: str) -> str:
        missing = [str(index) for index in range(10) if str(index) not in message]
        position = int(missing[0]) if len(missing) == 1 else -1
        if position == 2:
            time.sleep(0.2)
            with lock:
                order.append("earlier")
            return "changed"
        if position == 5:
            with lock:
                order.append("later-fast")
            return "changed"
        return "base"

    started = time.monotonic()
    result = investigate(TEXT, SEGMENTS, judge, baseline="base",
                          concurrency=10, trial_limit=10)
    assert result["spans"] == [[2, 3]]
    assert time.monotonic() - started >= 0.18


def test_async_probe():
    async def judge(message):
        await asyncio.sleep(0)
        return "changed" if "2" not in message and "5" not in message else "base"

    result = asyncio.run(investigate_async(
        TEXT, SEGMENTS, judge, baseline="base", concurrency=5, trial_limit=100,
    ))
    assert result["spans"] == [[2, 3], [5, 6]]
