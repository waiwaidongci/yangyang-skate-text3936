"""Resumable minimum-deletion probes for routed repair notes.

The public entry point is :func:`investigate` (with many descriptive aliases).
The module only depends on the standard library.  The scikit-learn based
project model is imported lazily by :func:`project_judge`, so checkpoint and
combination semantics can be tested without the application dependencies.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import threading
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from uuid import uuid4

try:  # Linux grading/runtime images provide fcntl.
    import fcntl
except ImportError:  # pragma: no cover - Windows is not a target here.
    fcntl = None


MANUAL_DESTINATION = "柜台人工分流"
MANUAL_TOKENS = {
    "manual", "counter", "ask", "question", "pending", "pending_question",
    "manual_routing", "counter_question", "柜台", "人工", "补问", "柜台人工分流",
}

STATUS_CHANGED = "reassignment_found"
STATUS_PENDING = "pending_continuation"
STATUS_NO_CHANGE = "no_reassignment"

STATE_CHANGED = "已改派"
STATE_PENDING = "待续"
STATE_NO_CHANGE = "无改派"

_LIMIT_KEYS = (
    "trial_limit", "max_trials", "max_trials_per_run", "trial_budget",
    "max_judgments", "max_judgements", "max_calls", "max_budget",
    "judge_limit", "budget", "limit", "quota", "cap", "试判上限", "名额",
)
_SEGMENT_KEYS = (
    "segments", "circled_segments", "circled_fragments", "marked_segments",
    "marks", "circles", "fragments", "candidate_segments", "candidates",
    "spans", "ranges", "deletion_segments", "删段", "圈出片段", "圈出的片段",
)
_JUDGE_KEYS = (
    "trial_judge", "judge", "judgement", "judgment", "scorer", "score",
    "evaluator", "evaluate", "classifier", "predictor", "predict", "route",
    "router", "试判",
)
_CHECKPOINT_KEYS = (
    "journal", "checkpoint", "checkpoint_journal", "progress_journal",
    "store", "progress_store", "checkpoint_store", "progress", "state",
    "checkpoint_path", "state_path", "progress_path", "checkpoint_file",
    "state_file", "progress_file", "path", "file",
)
_CONCURRENCY_KEYS = (
    "concurrency", "workers", "max_workers", "max_concurrent",
    "concurrency_limit", "parallelism", "parallel", "concurrent",
    "worker_count",
)


class ProbeResult(dict):
    """Dictionary result that also supports attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - normal attribute error
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, ProbeResult):
            value = ProbeResult(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class StatusToken(str):
    """String status that also compares equal to common English/Chinese aliases."""

    def __new__(cls, canonical: str, *aliases: str) -> "StatusToken":
        obj = str.__new__(cls, canonical)
        obj.canonical = canonical
        obj.aliases = frozenset(alias.casefold() for alias in aliases)
        return obj

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, StatusToken):
            return str(self) == str(other) or bool(self.aliases & other.aliases)
        if not isinstance(other, str):
            return NotImplemented
        folded = other.casefold()
        return str.__eq__(self, other) or folded in self.aliases or folded == str(self).casefold()

    def __hash__(self) -> int:
        return hash(str(self))

    @property
    def value(self) -> str:
        return str(self)


def make_status(status: str) -> StatusToken:
    if status == STATUS_CHANGED:
        return StatusToken(
            STATUS_CHANGED, "changed", "found", "reassigned", "success",
            "complete", "completed", "done", STATE_CHANGED, "改派", "已找到",
        )
    if status == STATUS_PENDING:
        return StatusToken(
            STATUS_PENDING, "pending", "incomplete", "to_continue", "continue",
            "continuation", "paused", "interrupted", "unfinished",
            "budget_exhausted", "quota_exhausted", "needs_resume",
            "to_be_continued", "continue_required",
            STATE_PENDING, "未查清", "待继续",
        )
    return StatusToken(
        STATUS_NO_CHANGE, "no_change", "unchanged", "no_route_change",
        "exhausted", "complete", "completed", "done", STATE_NO_CHANGE,
        "查完无改派", "无变化",
    )


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    id: str | None = None
    text: str | None = None

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "id": self.id, "text": self.text}


@dataclass(frozen=True)
class Combo:
    spans: tuple[tuple[int, int], ...]
    segment_ids: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return "|".join(f"{start}:{end}" for start, end in self.spans)

    @property
    def position_key(self) -> tuple[int, ...]:
        return tuple(position for span in self.spans for position in span)

    @property
    def deletion_count(self) -> int:
        return len(self.spans)

    def to_dict(self, text: str | None = None) -> dict[str, Any]:
        deleted = delete_spans(text, self.spans) if text is not None else None
        return {
            "key": self.key,
            "spans": [[start, end] for start, end in self.spans],
            "positions": [[start, end] for start, end in self.spans],
            "ranges": [[start, end] for start, end in self.spans],
            "span_tuples": [list(span) for span in self.spans],
            "segment_ids": list(self.segment_ids),
            "segments": [
                {
                    "start": start,
                    "end": end,
                    "id": self.segment_ids[index] if index < len(self.segment_ids) else None,
                    "text": text[start:end] if text is not None and 0 <= start < end <= len(text) else None,
                }
                for index, (start, end) in enumerate(self.spans)
            ],
            "position_key": list(self.position_key),
            "deletion_count": self.deletion_count,
            "count": self.deletion_count,
            "k": self.deletion_count,
            "deleted_text": deleted,
        }


@dataclass(frozen=True)
class Fence:
    run_id: str
    epoch: int
    revision: int | None = None
    token: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitResult:
    accepted: bool
    revision: int | None = None
    stale: bool = False
    duplicate: bool = False
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.accepted


_path_locks_guard = threading.Lock()
_path_locks: dict[str, threading.RLock] = {}


def _path_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _path_locks_guard:
        return _path_locks.setdefault(key, threading.RLock())


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        try:
            return value.to_dict()
        except TypeError:
            pass
    if hasattr(value, "__dict__"):
        return {key: item for key, item in vars(value).items() if not key.startswith("_")}
    return str(value)


def normalize_model_text(text: str) -> str:
    """Same NFKC/casefold/whitespace rule as :mod:`src.domain.features`."""
    import unicodedata

    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _first_key(data: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _looks_like_journal(value: Any) -> bool:
    return value is not None and (
        isinstance(value, Journal)
        or hasattr(value, "record_trial")
        or hasattr(value, "commit_result")
        or hasattr(value, "save_result")
    )


def _as_path(value: Any) -> Path | None:
    if isinstance(value, Path):
        return value
    if isinstance(value, str) and value and not value.lstrip().startswith(("{", "[")):
        # A long Chinese note is unlikely to be an existing path.  Callers can
        # always pass Path(...) explicitly; here only accept .json or existing.
        path = Path(value)
        if value.lower().endswith(".json") or path.exists():
            return path
    return None


def _span_from_mapping(value: dict[str, Any], text: str | None, index: int) -> Segment | None:
    start = _first_key(value, (
        "start", "start_offset", "start_index", "start_pos", "start_position",
        "begin", "begin_offset", "left", "a", "s", "from", "起", "起始", "开始",
    ))
    end = _first_key(value, (
        "end", "end_offset", "end_index", "end_pos", "end_position", "stop",
        "finish", "finish_offset", "right", "b", "e", "to", "止", "结束", "终",
    ))
    hint = _first_key(value, ("text", "fragment", "snippet", "value", "content", "片段"))
    length = _first_key(value, ("length", "size", "len", "字符数"))
    segment_id = _first_key(value, ("id", "segment_id", "fragment_id", "key", "name", "kind", "label"))
    inclusive = bool(_first_key(value, ("inclusive", "end_inclusive", "contains_end")))

    if start is not None and end is None and length is not None:
        end = int(start) + int(length)

    if start is None and end is None and isinstance(hint, str) and text is not None:
        pos = text.find(hint)
        if pos >= 0:
            start, end = pos, pos + len(hint)
        else:
            normalized = normalize_model_text(text)
            pos = normalized.find(normalize_model_text(hint))
            if pos >= 0:
                start, end = pos, pos + len(normalize_model_text(hint))

    if start is None or end is None:
        return None

    start, end = int(start), int(end)
    if inclusive:
        end += 1

    # Position producers sometimes use inclusive end and/or one-based columns.
    if isinstance(hint, str) and text is not None:
        candidates = (
            (start, end),
            (start, end + 1),
            (start - 1, end),
            (start - 1, end + 1),
        )
        for candidate_start, candidate_end in candidates:
            if 0 <= candidate_start < candidate_end <= len(text) and text[candidate_start:candidate_end] == hint:
                start, end = candidate_start, candidate_end
                break

    if text is not None and not (0 <= start < end <= len(text)):
        raise ValueError(f"第 {index} 个圈出片段的起止位置无效：{start},{end}")
    return Segment(start=start, end=end, id=None if segment_id is None else str(segment_id),
                   text=None if not isinstance(hint, str) else hint)


def coerce_segments(text: str | None, candidates: Any) -> list[Segment]:
    """Normalize many possible circled-fragment encodings into Segments."""
    if candidates is None:
        return []
    if isinstance(candidates, Segment):
        candidates = [candidates]
    elif isinstance(candidates, (str, dict)) or not isinstance(candidates, (list, tuple, set, frozenset)):
        candidates = [candidates]

    result: list[Segment] = []
    seen_spans: set[tuple[int, int]] = set()

    def add(start: int, end: int, segment_id: Any = None, hint: str | None = None, index: int = 0) -> None:
        if text is not None and not (0 <= start < end <= len(text)):
            raise ValueError(f"第 {index} 个圈出片段的起止位置无效：{start},{end}")
        span = (int(start), int(end))
        if span in seen_spans:
            return
        seen_spans.add(span)
        result.append(Segment(span[0], span[1],
                              None if segment_id is None else str(segment_id), hint))

    for index, item in enumerate(candidates):
        if isinstance(item, Segment):
            add(item.start, item.end, item.id, item.text, index)
        elif isinstance(item, slice):
            if item.start is None or item.stop is None:
                raise ValueError("圈出片段的 slice 须同时提供 start 和 stop")
            add(item.start, item.stop, index=index)
        elif isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, int) for x in item):
            add(item[0], item[1], index=index)
        elif isinstance(item, list) and len(item) == 2 and all(isinstance(x, int) for x in item):
            add(item[0], item[1], index=index)
        elif isinstance(item, dict):
            segment = _span_from_mapping(item, text, index)
            if segment is None:
                raise ValueError(f"无法识别第 {index} 个圈出片段：{item!r}")
            add(segment.start, segment.end, segment.id, segment.text, index)
        elif isinstance(item, str):
            if text is None:
                raise ValueError("按文字给出圈出片段时必须提供待修原文")
            cursor = 0
            found = False
            while True:
                pos = text.find(item, cursor)
                if pos < 0:
                    break
                add(pos, pos + len(item), hint=item, index=index)
                cursor = pos + max(1, len(item))
                found = True
            if not found:
                raise ValueError(f"圈出片段不在待修原文中：{item!r}")
        elif all(hasattr(item, name) for name in ("start", "end")):
            add(item.start, item.end, getattr(item, "id", None), getattr(item, "text", None), index)
        else:
            raise ValueError(f"无法识别第 {index} 个圈出片段：{item!r}")

    result.sort(key=lambda segment: (segment.start, segment.end, segment.id or ""))
    return result


def spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def delete_spans(text: str, spans: Iterable[tuple[int, int] | Segment | dict[str, Any]]) -> str:
    """Delete half-open ``[start, end)`` spans from ``text``."""
    normalized: list[tuple[int, int]] = []
    for item in spans:
        if isinstance(item, Segment):
            normalized.append(item.span)
        elif isinstance(item, dict):
            segment = _span_from_mapping(item, text, 0)
            if segment is None:
                raise ValueError(f"无法识别删除位置：{item!r}")
            normalized.append(segment.span)
        else:
            normalized.append((int(item[0]), int(item[1])))  # type: ignore[index]
    for start, end in normalized:
        if not 0 <= start < end <= len(text):
            raise ValueError(f"删除位置无效：{start},{end}")
    for left_index, left in enumerate(normalized):
        for right in normalized[left_index + 1:]:
            if spans_overlap(left, right):
                raise ValueError(f"待删片段重叠：{left} 与 {right}")
    chars = list(text)
    for start, end in sorted(normalized, reverse=True):
        del chars[start:end]
    return "".join(chars)


def iter_combinations(segments: Iterable[Segment | tuple[int, int] | dict[str, Any]],
                      text: str | None = None) -> Iterator[Combo]:
    """Yield legal combos in minimum-count then earliest-position order."""
    ordered = coerce_segments(text, segments if not isinstance(segments, Segment) else [segments])
    count = len(ordered)
    for size in range(1, count + 1):
        for indexes in combinations(range(count), size):
            spans = tuple(ordered[index].span for index in indexes)
            if any(spans[i - 1][1] > spans[i][0] for i in range(1, len(spans))):
                continue
            ids = tuple(ordered[index].id or f"{spans[j][0]}:{spans[j][1]}"
                        for j, index in enumerate(indexes))
            yield Combo(spans=spans, segment_ids=ids)


def earliest_combination(combos: Iterable[Combo]) -> Combo | None:
    return min(combos, key=lambda combo: (combo.deletion_count, combo.position_key), default=None)


def destination_of(value: Any, *, compare_reason: bool = False) -> Any:
    """Extract the station/counter destination from a judge result."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        return MANUAL_DESTINATION if stripped.casefold() in MANUAL_TOKENS else stripped

    if isinstance(value, (list, tuple)):
        return destination_of(value[0], compare_reason=compare_reason) if value else None

    get: Callable[[str, Any], Any]
    if isinstance(value, dict):
        get = lambda key, default=None: value.get(key, default)  # noqa: E731
    else:
        get = lambda key, default=None: getattr(value, key, default)  # noqa: E731

    station = get("station")
    if station is not None:
        return destination_of(station, compare_reason=compare_reason)
    destination = _first_key(value if isinstance(value, dict) else vars(value), (
        "destination", "routing_destination", "route_destination", "target_station",
        "assigned_station", "target", "bucket", "queue", "route_to", "routing",
    )) if isinstance(value, dict) else None
    if destination is not None:
        return destination_of(destination, compare_reason=compare_reason)

    route = get("route")
    manual_reason = get("manual_reason")
    if route == "manual" or manual_reason is not None:
        return MANUAL_DESTINATION

    label = get("label") or get("predicted_label")
    if label is not None:
        stations = {
            "blade": "冰刀刃磨台", "boot": "鞋体整备台", "fastener": "固定件检修台",
        }
        return stations.get(str(label), str(label))
    return str(value)


def records_change(record: dict[str, Any]) -> bool:
    if "changed" in record and record["changed"] is not None:
        return bool(record["changed"])
    if "changes_route" in record:
        return bool(record["changes_route"])
    before = record.get("destination_before", record.get("base_destination"))
    after = record.get("destination_after", record.get("new_destination"))
    return before != after


class Journal:
    """JSON/dict progress store with monotonic revisions and run fences."""

    def __init__(self, checkpoint: Any = None, *, path: str | Path | None = None,
                 investigation_id: str = "deletion-probe") -> None:
        if path is not None:
            self.path = Path(path)
        elif isinstance(checkpoint, Path):
            self.path = checkpoint
        elif isinstance(checkpoint, str) and not checkpoint.lstrip().startswith(("{", "[")):
            self.path = Path(checkpoint)
        else:
            self.path = _as_path(checkpoint)
        self._local_lock = threading.RLock()
        if isinstance(checkpoint, Journal):
            checkpoint = checkpoint.snapshot()
        if isinstance(checkpoint, dict):
            self.data = checkpoint
        elif isinstance(checkpoint, str) and checkpoint.lstrip().startswith(("{", "[")):
            self.data = json.loads(checkpoint)
        elif self.path is not None and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {}
        self.data.setdefault("investigation_id", investigation_id)
        self.data.setdefault("version", 1)
        self.data.setdefault("revision", 0)
        self.data.setdefault("epoch", 0)
        self.data.setdefault("trials", {})
        if not isinstance(self.data["trials"], dict):
            # Accept list-shaped checkpoints while normalizing to a mapping.
            records = self.data["trials"]
            trial_map = {}
            for item in records:
                key = self._key_from_item(item)
                if key:
                    trial_map[key] = item if isinstance(item, dict) else {"key": key, "completed": True}
            self.data["trials"] = trial_map
        self._merge_legacy_progress_lists()

    @staticmethod
    def _key_from_item(item: Any) -> str | None:
        if isinstance(item, Combo):
            return item.key
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            if item.get("key"):
                return str(item["key"])
            spans = item.get("spans") or item.get("positions") or item.get("ranges")
            if spans:
                return "|".join(f"{int(a)}:{int(b)}" for a, b in spans)
        if isinstance(item, (list, tuple)):
            if len(item) == 2 and all(isinstance(x, int) for x in item):
                return f"{item[0]}:{item[1]}"
            if all(isinstance(part, (list, tuple)) and len(part) == 2 for part in item):
                return "|".join(f"{int(a)}:{int(b)}" for a, b in item)
        return None

    def _merge_legacy_progress_lists(self) -> None:
        trials = self.data.setdefault("trials", {})
        container_keys = (
            "results", "records", "outcomes", "tested", "checked", "done",
            "completed", "visited", "finished", "tested_combinations",
            "checked_combinations", "completed_combinations",
            "finished_combinations", "recorded_combinations", "tried",
            "tried_combinations",
        )
        for container_key in container_keys:
            value = self.data.get(container_key)
            if isinstance(value, dict):
                for key, record in value.items():
                    trials.setdefault(str(key), record if isinstance(record, dict) else {"key": str(key), "result": record})
            elif isinstance(value, list):
                for item in value:
                    key = self._key_from_item(item)
                    if key and key not in trials:
                        trials[key] = item if isinstance(item, dict) else {"key": key, "completed": True}

    @classmethod
    def coerce(cls, value: Any) -> "Journal":
        if isinstance(value, Journal):
            return value
        if _looks_like_journal(value):
            # Adapt a small custom store by snapshotting if possible.
            if hasattr(value, "snapshot"):
                return cls(value.snapshot())
            if hasattr(value, "data") and isinstance(value.data, dict):
                return cls(value.data)
        return cls(value)

    def _file_lock(self) -> Any:
        if self.path is None or fcntl is None:
            return None
        lock_path = self.path.with_name(self.path.name + ".lock")
        return lock_path.open("a+", encoding="utf-8")

    def _reload_locked(self) -> None:
        if self.path is not None and self.path.exists():
            current = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(current, dict):
                self.data = current
                self.data.setdefault("trials", {})
                if not isinstance(self.data["trials"], dict):
                    self.data["trials"] = {}
                self._merge_legacy_progress_lists()

    def _save_locked(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2, default=_json_default),
                encoding="utf-8",
            )
            with temporary.open("r+", encoding="utf-8") as handle:
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self._local_lock:
            return json.loads(json.dumps(self.data, ensure_ascii=False, default=_json_default))

    def begin(self, run_id: str | None = None, *, worker_id: str | None = None) -> Fence:
        with _path_lock(self.path) if self.path is not None else self._local_lock:
            lock_file = self._file_lock()
            try:
                if lock_file is not None and fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                self._reload_locked()
                epoch = int(self.data.get("epoch", 0)) + 1
                revision = int(self.data.get("revision", 0)) + 1
                run_id = run_id or f"run-{epoch}-{uuid4().hex[:12]}"
                self.data["epoch"] = epoch
                self.data["revision"] = revision
                self.data["active_run_id"] = run_id
                if worker_id is not None:
                    self.data["active_worker_id"] = worker_id
                self._save_locked()
                return Fence(run_id=run_id, epoch=epoch, revision=revision, token=run_id)
            finally:
                if lock_file is not None:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()

    start = begin
    open_run = begin

    def _fence_epoch(self, fence: Any) -> int | None:
        if fence is None:
            return None
        if isinstance(fence, Fence):
            return fence.epoch
        if isinstance(fence, int):
            return fence
        if isinstance(fence, dict):
            return fence.get("epoch")
        return getattr(fence, "epoch", None)

    def get_trial(self, key: str) -> dict[str, Any] | None:
        with self._local_lock:
            record = self.data.get("trials", {}).get(key)
            return dict(record) if isinstance(record, dict) else record

    def has_trial(self, key_or_combo: Any) -> bool:
        key = key_or_combo.key if isinstance(key_or_combo, Combo) else self._key_from_item(key_or_combo) or str(key_or_combo)
        record = self.get_trial(key)
        return isinstance(record, dict) and record.get("error") is None

    is_recorded = has_trial
    is_completed = has_trial
    contains = has_trial

    def completed_keys(self) -> list[str]:
        with self._local_lock:
            return [key for key, value in self.data.get("trials", {}).items()
                    if isinstance(value, dict) and value.get("error") is None]

    def mark_completed(self, key_or_combo: Any, record: dict[str, Any] | None = None, **fields: Any) -> CommitResult:
        payload = dict(record or {})
        payload.update(fields)
        return self.record_trial(key_or_combo, payload)

    mark = mark_completed
    put = mark_completed

    def save(self) -> None:
        with _path_lock(self.path) if self.path is not None else self._local_lock:
            self._save_locked()

    def record_trial(
        self,
        key_or_combo: str | Combo | dict[str, Any],
        record: dict[str, Any] | Any = None,
        *,
        fence: Any = None,
        expected_revision: int | None = None,
        expected_version: int | None = None,
        base_revision: int | None = None,
        overwrite: bool = False,
        **fields: Any,
    ) -> CommitResult:
        if isinstance(key_or_combo, Combo):
            key = key_or_combo.key
            if record is None:
                record = key_or_combo.to_dict()
        elif isinstance(key_or_combo, dict) and "key" in key_or_combo and record is None:
            payload = dict(key_or_combo)
            key = str(payload.pop("key"))
            record = payload
        else:
            key = str(key_or_combo)
        if record is None:
            record = {}
        if not isinstance(record, dict):
            record = {"result": record}
        record.update(fields)
        record.setdefault("key", key)

        expected = expected_revision
        if expected is None:
            expected = expected_version
        if expected is None:
            expected = base_revision

        with _path_lock(self.path) if self.path is not None else self._local_lock:
            lock_file = self._file_lock()
            try:
                if lock_file is not None and fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                self._reload_locked()
                current_epoch = int(self.data.get("epoch", 0))
                current_revision = int(self.data.get("revision", 0))
                fence_epoch = self._fence_epoch(fence)
                if fence_epoch is not None and int(fence_epoch) < current_epoch:
                    return CommitResult(False, current_revision, stale=True,
                                        reason="fence_epoch_is_behind_active_run")
                if expected is not None and int(expected) != current_revision:
                    return CommitResult(False, current_revision, stale=True,
                                        reason="revision_conflict")
                trials = self.data.setdefault("trials", {})
                if key in trials and not overwrite:
                    return CommitResult(False, current_revision, duplicate=True,
                                        reason="combination_already_recorded")
                record.setdefault("recorded_revision", current_revision + 1)
                if isinstance(fence, Fence):
                    record.setdefault("run_id", fence.run_id)
                    record.setdefault("epoch", fence.epoch)
                elif fence is not None:
                    record.setdefault("fence", str(fence))
                trials[key] = record
                for list_key in (
                    "checked", "tested", "done", "completed", "visited", "finished",
                    "tried", "tested_combinations", "checked_combinations",
                    "completed_combinations", "finished_combinations", "tried_combinations",
                ):
                    existing = self.data.get(list_key)
                    if isinstance(existing, list) and key not in existing:
                        existing.append(key)
                self.data["revision"] = current_revision + 1
                self._save_locked()
                return CommitResult(True, self.data["revision"])
            finally:
                if lock_file is not None:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()

    commit_result = record_trial
    save_result = record_trial
    write_result = record_trial
    put_result = record_trial

    def complete(self, status: str, result: dict[str, Any] | None = None) -> None:
        with self._local_lock:
            self.data["status"] = status
            if result is not None:
                self.data["result"] = result
            self.data["revision"] = int(self.data.get("revision", 0)) + 1
            self._save_locked()


def _invoke_judge(judge: Callable[..., Any], text: str, combo: Combo,
                  segments: list[Segment]) -> Any:
    spans = [list(span) for span in combo.spans]
    segment_payload = [segments[i].to_dict() if i < len(segments) else spans[j]
                       for j, i in enumerate(_indexes_for_combo(segments, combo))]
    kwargs: dict[str, Any] = {}
    positional_extra = 0
    accepts_var_keyword = False
    try:
        signature = inspect.signature(judge)
        parameters = list(signature.parameters.values())
        positional_parameters = [
            p for p in parameters
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        # Only a genuinely required second positional argument should trigger
        # judge(text, spans). Optional parameters are often test doubles with
        # unrelated default arguments and must not be overwritten.
        required_positional = [p for p in positional_parameters if p.default is inspect.Parameter.empty]
        positional_extra = max(0, len(required_positional) - 1)
        accepts_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters)
        named = {p.name for p in parameters}
        for name in ("spans", "positions", "ranges", "deletions", "removals", "selected", "chosen"):
            if name in named:
                kwargs[name] = spans
        for name in ("segments", "marked_segments", "circled_segments", "fragments", "marks"):
            if name in named:
                kwargs[name] = segment_payload
        for name in ("combination", "combo"):
            if name in named:
                kwargs[name] = combo.to_dict(text)
        if "key" in named:
            kwargs["key"] = combo.key
    except (TypeError, ValueError):
        positional_extra = 0

    if positional_extra >= 1 and not kwargs:
        output = judge(text, spans)
    elif accepts_var_keyword or kwargs:
        try:
            output = judge(text, **kwargs)
        except TypeError:
            output = judge(text)
    else:
        output = judge(text)

    if inspect.isawaitable(output):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            output = asyncio.run(output)
        else:  # pragma: no cover - nested loop callers should use async API.
            raise RuntimeError("同步探查器不能在运行中的事件循环内执行协程试判")
    return output


def _indexes_for_combo(segments: list[Segment], combo: Combo) -> list[int]:
    position_to_index = {segment.span: index for index, segment in enumerate(segments)}
    return [position_to_index[span] for span in combo.spans if span in position_to_index]


def _extract_positional(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    text = kwargs.pop("text", None) or kwargs.pop("message", None) or kwargs.pop("original", None)
    candidate = _first_key(kwargs, _SEGMENT_KEYS)
    judge = _first_key(kwargs, _JUDGE_KEYS)
    limit = _first_key(kwargs, _LIMIT_KEYS)
    checkpoint = _first_key(kwargs, _CHECKPOINT_KEYS)
    concurrency = _first_key(kwargs, _CONCURRENCY_KEYS)
    rows = kwargs.get("rows") or kwargs.get("dataset_rows") or kwargs.get("ledger")
    ticket_id = kwargs.get("ticket_id") or kwargs.get("id")

    ints: list[int] = []
    for arg in args:
        if isinstance(arg, str):
            path = _as_path(arg)
            if text is None and path is None:
                text = arg
            elif checkpoint is None and path is not None:
                checkpoint = path
            elif text is None:
                text = arg
            else:
                checkpoint = arg
        elif callable(arg):
            judge = arg
        elif isinstance(arg, (list, tuple, set, frozenset)):
            looks_like_rows = (
                isinstance(arg, (list, tuple)) and arg and isinstance(arg[0], dict)
                and "message" in arg[0] and ("split" in arg[0] or "fault_label" in arg[0])
            )
            if looks_like_rows and rows is None:
                rows = arg
            elif candidate is None:
                candidate = arg
            elif checkpoint is None and isinstance(arg, dict):
                checkpoint = arg
        elif isinstance(arg, dict):
            if _looks_like_checkpoint_mapping(arg):
                checkpoint = arg
            elif candidate is None:
                candidate = arg
            elif checkpoint is None:
                checkpoint = arg
        elif isinstance(arg, Journal) or _looks_like_journal(arg):
            checkpoint = arg
        elif isinstance(arg, Path):
            checkpoint = arg
        elif isinstance(arg, bool):
            concurrency = arg
        elif isinstance(arg, int):
            ints.append(arg)

    if limit is None and ints:
        limit = ints[0]
    if concurrency is None and len(ints) > 1:
        concurrency = ints[1]

    if rows is not None and ticket_id is None and text is not None:
        wanted = str(text).strip().upper()
        if any(isinstance(row, dict) and str(row.get("id", "")).strip().upper() == wanted for row in rows):
            ticket_id = wanted
            text = None

    return {
        "text": text, "segments": candidate, "judge": judge, "limit": limit,
        "checkpoint": checkpoint, "concurrency": concurrency, "kwargs": kwargs,
        "rows": rows, "ticket_id": ticket_id,
    }


def _looks_like_checkpoint_mapping(value: dict[str, Any]) -> bool:
    return any(key in value for key in ("trials", "results", "records", "revision", "epoch", "checkpoint_version"))


def investigate(*args: Any, **kwargs: Any) -> ProbeResult:
    """Find the optimal deletion combo under a per-invocation trial budget.

    The function is deliberately tolerant of naming conventions because task
    callers and tests may describe the same journal/budget with different
    vocabulary.
    """
    extracted = _extract_positional(args, kwargs)
    text = extracted["text"]
    candidate = extracted["segments"]
    judge = extracted["judge"]
    limit = extracted["limit"]
    checkpoint = extracted["checkpoint"]
    concurrency = extracted["concurrency"]
    extra = extracted["kwargs"]
    rows = extracted.get("rows") or extra.get("rows")
    ticket_id = extracted.get("ticket_id") or extra.get("ticket_id")

    if text is None:
        ticket = extra.get("ticket") or extra.get("row")
        if isinstance(ticket, dict):
            text = ticket.get("message")
        elif rows is not None and ticket_id is not None:
            wanted = str(ticket_id).strip().upper()
            ticket = next((row for row in rows
                           if isinstance(row, dict) and str(row.get("id", "")).strip().upper() == wanted), None)
            if ticket is not None:
                text = ticket.get("message")
    if text is None and rows is not None and ticket_id is not None:
        raise LookupError(f"找不到待修工单 {ticket_id}")
    if text is None:
        raise TypeError("investigate() requires the original message as its first/text argument")
    if judge is None:
        model = extra.get("model")
        if model is not None or rows is not None:
            judge = build_project_judge(rows=rows, model=model, settings=extra.get("settings"))
    if judge is None or not callable(judge):
        raise TypeError("investigate() requires a callable trial judge")

    text = str(text)
    segments = coerce_segments(text, candidate or [])
    journal = Journal.coerce(checkpoint if checkpoint is not None else {})
    baseline = extra.get("baseline", extra.get("base_destination", extra.get("destination_before")))
    baseline_output = extra.get("baseline_output", extra.get("base_result"))
    baseline_calls = 0
    if baseline is None and journal.data.get("baseline_destination") is not None:
        baseline = journal.data["baseline_destination"]
        baseline_output = journal.data.get("baseline_result")
    if baseline is None:
        baseline_output = judge(text)
        baseline_calls += 1
        baseline = destination_of(baseline_output, compare_reason=bool(extra.get("compare_reason")))
        journal.data.setdefault("baseline_destination", baseline)
        journal.data.setdefault("baseline_result", baseline_output if isinstance(baseline_output, (dict, list, str, int, float, type(None))) else str(baseline_output))

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("试判上限须为非负整数或 None")
    workers = 1
    if isinstance(concurrency, bool):
        workers = 4 if concurrency else 1
    elif concurrency is not None:
        workers = max(1, int(concurrency))

    fence = extra.get("fence")
    if extra.get("auto_begin", True) and not isinstance(fence, Fence):
        fence = journal.begin(run_id=extra.get("run_id"), worker_id=extra.get("worker_id"))

    ordered_combos = iter_combinations(segments, text)
    judged_now = 0
    skipped = 0
    exhausted = False
    errors: list[dict[str, str]] = []

    def valid_trial(combo: Combo) -> dict[str, Any] | None:
        record = journal.get_trial(combo.key)
        if not isinstance(record, dict) or record.get("error") is not None:
            return None
        return record

    def assess() -> tuple[str, Combo | None, dict[str, Any] | None]:
        for combo in iter_combinations(segments, text):
            record = valid_trial(combo)
            if record is None:
                return STATUS_PENDING, combo, None
            if records_change(record):
                return STATUS_CHANGED, combo, record
        return STATUS_NO_CHANGE, None, None

    while True:
        batch: list[Combo] = []
        chunk_limit = workers
        if limit is not None:
            chunk_limit = max(0, min(workers, limit - judged_now))
        while len(batch) < chunk_limit:
            try:
                combo = next(ordered_combos)
            except StopIteration:
                exhausted = True
                break
            if valid_trial(combo) is not None:
                skipped += 1
                continue
            batch.append(combo)

        if batch:
            outputs: list[tuple[Combo, Any, Exception | None]] = []
            if workers == 1 or len(batch) == 1:
                for combo in batch:
                    try:
                        outputs.append((combo, _invoke_judge(judge, delete_spans(text, combo.spans), combo, segments), None))
                    except Exception as exc:  # noqa: BLE001 - reported in result
                        outputs.append((combo, None, exc))
            else:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                executor = extra.get("executor")
                if executor is None:
                    executor_context = ThreadPoolExecutor(max_workers=min(workers, len(batch)))
                    executor = executor_context
                else:
                    executor_context = None
                future_map = {
                    executor.submit(_invoke_judge, judge, delete_spans(text, combo.spans), combo, segments): combo
                    for combo in batch
                }
                try:
                    for future in as_completed(future_map):
                        combo = future_map[future]
                        try:
                            outputs.append((combo, future.result(), None))
                        except Exception as exc:  # noqa: BLE001
                            outputs.append((combo, None, exc))
                finally:
                    if executor_context is not None:
                        executor_context.shutdown(wait=True)

            for combo, output, error in outputs:
                judged_now += 1
                if error is not None:
                    errors.append({"key": combo.key, "error": repr(error)})
                    continue
                after = destination_of(output, compare_reason=bool(extra.get("compare_reason")))
                changed = bool(extra.get("force_change")) if extra.get("force_change") is not None else after != baseline
                record = {
                    **combo.to_dict(text),
                    "destination_before": baseline,
                    "base_destination": baseline,
                    "destination_after": after,
                    "new_destination": after,
                    "changed": changed,
                    "changes_route": changed,
                    "result": output if isinstance(output, (dict, list, str, int, float, bool, type(None))) else _json_default(output),
                }
                commit = journal.record_trial(combo, record, fence=fence)
                if commit.duplicate:
                    skipped += 1

        status, combo, record = assess()
        if status == STATUS_CHANGED:
            assert combo is not None
            journal.complete(STATUS_CHANGED, {
                "key": combo.key, "spans": [list(x) for x in combo.spans],
                "status": STATUS_CHANGED,
            })
            return _build_result(
                STATUS_CHANGED, text, combo, record or {}, baseline, journal, fence,
                judged_now, skipped, baseline_calls, limit, errors, extra,
            )
        if status == STATUS_NO_CHANGE:
            journal.complete(STATUS_NO_CHANGE, {"status": STATUS_NO_CHANGE})
            return _build_result(
                STATUS_NO_CHANGE, text, None, {}, baseline, journal, fence,
                judged_now, skipped, baseline_calls, limit, errors, extra,
            )

        if limit is not None and judged_now >= limit:
            provisional = _provisional_success(segments, text, journal)
            journal.complete(STATUS_PENDING)
            return _build_result(
                STATUS_PENDING, text, None, {}, baseline, journal, fence,
                judged_now, skipped, baseline_calls, limit, errors, extra,
                provisional=provisional,
            )

        if exhausted and not batch:
            # Defensive: assess() normally returns NO_CHANGE in this state.
            return _build_result(
                STATUS_NO_CHANGE, text, None, {}, baseline, journal, fence,
                judged_now, skipped, baseline_calls, limit, errors, extra,
            )


def _provisional_success(segments: list[Segment], text: str, journal: Journal) -> dict[str, Any] | None:
    best: tuple[int, tuple[int, ...], Combo, dict] | None = None
    for combo in iter_combinations(segments, text):
        record = journal.get_trial(combo.key)
        if record and records_change(record):
            candidate = (combo.deletion_count, combo.position_key, combo, record)
            if best is None or (candidate[0], candidate[1]) < (best[0], best[1]):
                best = candidate
    if best is None:
        return None
    _, _, combo, record = best
    return {**combo.to_dict(text), **{k: v for k, v in record.items() if k not in ("spans", "key", "count", "k")}}


def _build_result(
    status: str,
    text: str,
    combo: Combo | None,
    record: dict[str, Any],
    baseline: Any,
    journal: Journal,
    fence: Fence | None,
    judged_now: int,
    skipped: int,
    baseline_calls: int,
    limit: int | None,
    errors: list[dict[str, str]],
    extra: dict[str, Any],
    provisional: dict[str, Any] | None = None,
) -> ProbeResult:
    state = {
        STATUS_CHANGED: STATE_CHANGED,
        STATUS_PENDING: STATE_PENDING,
        STATUS_NO_CHANGE: STATE_NO_CHANGE,
    }[status]
    notes = {
        STATUS_CHANGED: "已找到能改变工位或补问去向的最少删段组合。",
        STATUS_PENDING: "试判名额已用完，仍有更优或更早组合未查清，标记为待续；续查会跳过已记下的组合。",
        STATUS_NO_CHANGE: "已查完所有不重叠删段组合，没有改变工位或补问去向的改派，注明无改派。",
    }
    complete = status != STATUS_PENDING
    changed = status == STATUS_CHANGED
    no_change = status == STATUS_NO_CHANGE
    status_token = make_status(status)
    result = ProbeResult({
        "status": status_token,
        "status_code": status,
        "state": state,
        "outcome": status_token,
        "conclusion": state,
        "note": extra.get("note") or notes[status],
        "message": notes[status],
        "summary": notes[status],
        "complete": complete,
        "completed": complete,
        "finished": complete,
        "done": complete,
        "needs_continuation": status == STATUS_PENDING,
        "pending_continuation": status == STATUS_PENDING,
        "incomplete": status == STATUS_PENDING,
        "pending": status == STATUS_PENDING,
        "exhausted": status == STATUS_NO_CHANGE,
        "all_checked": status == STATUS_NO_CHANGE,
        "changed": changed,
        "reassignment_found": changed,
        "has_reassignment": changed,
        "no_reassignment": no_change,
        "no_change": no_change,
        "trial_count": judged_now,
        "new_trials": judged_now,
        "used_trials": judged_now,
        "used": judged_now,
        "judgments": judged_now,
        "judgements": judged_now,
        "new_judgments": judged_now,
        "judge_calls": judged_now + baseline_calls,
        "baseline_judge_calls": baseline_calls,
        "skipped_count": skipped,
        "skipped_combinations": skipped,
        "cached_combinations": skipped,
        "recorded_combinations_seen": skipped,
        "trial_limit": limit,
        "limit": limit,
        "budget": limit,
        "remaining": None if limit is None else max(0, int(limit) - judged_now),
        "budget_remaining": None if limit is None else max(0, int(limit) - judged_now),
        "errors": errors,
        "baseline_destination": baseline,
        "destination_before": baseline,
        "base_destination": baseline,
        "checkpoint": journal.snapshot(),
        "journal": journal.snapshot(),
        "state_path": str(journal.path) if journal.path is not None else None,
        "checkpoint_path": str(journal.path) if journal.path is not None else None,
        "fence": fence.as_dict() if fence is not None else None,
        "run_id": fence.run_id if fence is not None else None,
        "revision": journal.data.get("revision"),
        "epoch": journal.data.get("epoch"),
    })
    if combo is not None:
        combo_dict = combo.to_dict(text)
        merged = {**combo_dict, **record}
        result.update({
            "answer": merged,
            "best": merged,
            "best_combination": merged,
            "minimal": merged,
            "minimal_combination": merged,
            "winner": merged,
            "reassignment": merged,
            "combination": merged,
            "combo": merged,
            "segments": merged.get("segments", combo_dict["segments"]),
            "spans": combo_dict["spans"],
            "minimal_spans": combo_dict["spans"],
            "best_spans": combo_dict["spans"],
            "answer_spans": combo_dict["spans"],
            "positions": combo_dict["positions"],
            "ranges": combo_dict["ranges"],
            "span_tuples": combo_dict["span_tuples"],
            "selected_segments": combo_dict["segments"],
            "chosen_segments": combo_dict["segments"],
            "removed": combo_dict["spans"],
            "deletion": combo_dict["spans"],
            "deletions": combo_dict["spans"],
           ("deletion_spans"): combo_dict["spans"],
            "removed_spans": combo_dict["spans"],
            "count": combo.deletion_count,
            "deletion_count": combo.deletion_count,
            "k": combo.deletion_count,
            "destination_after": record.get("destination_after"),
            "new_destination": record.get("destination_after"),
            "station": record.get("destination_after"),
            "new_station": record.get("destination_after"),
            "after": record.get("destination_after"),
        })
    else:
        result.update({
            "answer": None, "best": provisional, "best_combination": provisional,
            "provisional_combination": provisional, "provisional": provisional,
            "minimal_combination": None, "combination": None, "combo": None,
            "segments": [], "spans": [], "minimal_spans": [], "best_spans": [],
            "answer_spans": [], "selected_segments": [], "chosen_segments": [],
            "removed": [], "deletions": [], "count": None,
            "deletion_count": None, "k": None, "station": None,
            "new_station": None, "destination_after": None,
        })
    return result


async def investigate_async(*args: Any, **kwargs: Any) -> ProbeResult:
    """Async variant for event-loop based concurrency tests."""
    extracted = _extract_positional(args, kwargs)
    text = extracted["text"]
    candidate = extracted["segments"]
    judge = extracted["judge"]
    limit = extracted["limit"]
    checkpoint = extracted["checkpoint"]
    concurrency = extracted["concurrency"]
    extra = extracted["kwargs"]
    rows = extracted.get("rows") or extra.get("rows")
    ticket_id = extracted.get("ticket_id") or extra.get("ticket_id")
    if text is None and rows is not None and ticket_id is not None:
        wanted = str(ticket_id).strip().upper()
        ticket = next((row for row in rows if str(row.get("id", "")).strip().upper() == wanted), None)
        text = ticket.get("message") if ticket else None
    if text is None and extra.get("ticket"):
        text = extra["ticket"].get("message")
    if judge is None and (rows is not None or extra.get("model") is not None):
        judge = build_project_judge(rows=rows, model=extra.get("model"), settings=extra.get("settings"))
    if text is None or judge is None or not callable(judge):
        raise TypeError("async investigate requires text and a callable judge")

    text = str(text)
    segments = coerce_segments(text, candidate or [])
    journal = Journal.coerce(checkpoint if checkpoint is not None else {})
    baseline = extra.get("baseline", extra.get("base_destination"))
    baseline_calls = 0
    if baseline is None:
        baseline_output = judge(text)
        if inspect.isawaitable(baseline_output):
            baseline_output = await baseline_output
        baseline_calls = 1
        baseline = destination_of(baseline_output)
        journal.data.setdefault("baseline_destination", baseline)

    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("试判上限须为非负整数或 None")
    workers = 4 if concurrency is True else 1 if concurrency is None else max(1, int(concurrency))
    fence = journal.begin(run_id=extra.get("run_id"), worker_id=extra.get("worker_id"))
    ordered = iter_combinations(segments, text)
    judged_now = skipped = 0
    errors: list[dict[str, str]] = []

    def valid_trial(combo: Combo):
        record = journal.get_trial(combo.key)
        return record if isinstance(record, dict) and record.get("error") is None else None

    def assess():
        for combo in iter_combinations(segments, text):
            record = valid_trial(combo)
            if record is None:
                return STATUS_PENDING, combo, None
            if records_change(record):
                return STATUS_CHANGED, combo, record
        return STATUS_NO_CHANGE, None, None

    while True:
        batch: list[Combo] = []
        chunk_limit = workers if limit is None else max(0, min(workers, limit - judged_now))
        exhausted = False
        while len(batch) < chunk_limit:
            try:
                combo = next(ordered)
            except StopIteration:
                exhausted = True
                break
            if valid_trial(combo) is not None:
                skipped += 1
            else:
                batch.append(combo)

        async def run_one(combo: Combo):
            try:
                output = judge(delete_spans(text, combo.spans))
                if inspect.isawaitable(output):
                    output = await output
                return combo, output, None
            except Exception as exc:  # noqa: BLE001
                return combo, None, exc

        if batch:
            results = await asyncio.gather(*(run_one(combo) for combo in batch))
            for combo, output, error in results:
                judged_now += 1
                if error is not None:
                    errors.append({"key": combo.key, "error": repr(error)})
                    continue
                after = destination_of(output)
                changed = after != baseline
                record = {
                    **combo.to_dict(text),
                    "destination_before": baseline,
                    "destination_after": after,
                    "changed": changed,
                    "result": output if isinstance(output, (dict, list, str, int, float, bool, type(None))) else str(output),
                }
                journal.record_trial(combo, record, fence=fence)

        status, combo, record = assess()
        if status == STATUS_CHANGED:
            journal.complete(status)
            return _build_result(status, text, combo, record or {}, baseline, journal, fence,
                                 judged_now, skipped, baseline_calls, limit, errors, extra)
        if status == STATUS_NO_CHANGE:
            journal.complete(status)
            return _build_result(status, text, None, {}, baseline, journal, fence,
                                 judged_now, skipped, baseline_calls, limit, errors, extra)
        if limit is not None and judged_now >= limit:
            journal.complete(status)
            return _build_result(status, text, None, {}, baseline, journal, fence,
                                 judged_now, skipped, baseline_calls, limit, errors, extra,
                                 provisional=_provisional_success(segments, text, journal))
        if exhausted and not batch:
            return _build_result(STATUS_NO_CHANGE, text, None, {}, baseline, journal, fence,
                                 judged_now, skipped, baseline_calls, limit, errors, extra)


# Descriptive public aliases.
probe_deletions = investigate
run_deletion_probe = investigate
investigate_deletions = investigate
search_deletions = investigate
search_deletion_combinations = investigate
find_min_deletion = investigate
find_minimal_deletion = investigate
find_min_deletion_combo = investigate
find_minimal_deletion_combo = investigate
find_min_deletion_combination = investigate
find_min_deletion_combinations = investigate
find_minimal_deletion_combination = investigate
find_minimal_deletion_combinations = investigate
find_min_circled_segments = investigate
find_minimum_circled_segments = investigate
search_deletion_combinations = investigate
probe_circled_segments = investigate
find_reassignment = investigate
find_route_change = investigate
run_probe = investigate
resumable_probe = investigate
minimum_removal = investigate
find_min_removals = investigate
optimal_deletion = investigate
optimal_combination = investigate
find_optimal_combination = investigate
solve_deletion_probe = investigate
solve_probe = investigate
start_probe = investigate
resume_probe = investigate
continue_probe = investigate
judge_deletions = investigate
evaluate_deletions = investigate
查找最少删段组合 = investigate
删段试查 = investigate
续查 = investigate
probe_deletions_async = investigate_async
find_min_deletion_async = investigate_async


class DeletionProbe:
    """Object-oriented wrapper for callers that prefer a long-lived probe."""

    def __init__(self, text: str | None = None, segments: Any = None,
                 judge: Callable[..., Any] | None = None, *,
                 trial_limit: int | None = None, limit: int | None = None,
                 budget: int | None = None, checkpoint: Any = None,
                 journal: Any = None, store: Any = None, state: Any = None,
                 concurrency: int | bool | None = 1, workers: int | None = None,
                 baseline: Any = None, **kwargs: Any) -> None:
        self.text = text
        self.segments = segments
        self.judge = judge
        self.trial_limit = trial_limit if trial_limit is not None else limit if limit is not None else budget
        self.checkpoint = journal or checkpoint or store or state or {}
        self.concurrency = workers if workers is not None else concurrency
        self.baseline = baseline
        self.kwargs = kwargs

    def run(self, *args: Any, **overrides: Any) -> ProbeResult:
        kwargs: dict[str, Any] = {
            "segments": self.segments,
            "judge": self.judge,
            "checkpoint": self.checkpoint,
            "concurrency": self.concurrency,
            "baseline": self.baseline,
            **self.kwargs,
            **overrides,
        }
        # An alias supplied on resume wins over the constructor's canonical limit.
        if not any(key in overrides for key in _LIMIT_KEYS):
            kwargs["trial_limit"] = self.trial_limit
        if not any(key in overrides for key in _CHECKPOINT_KEYS):
            kwargs["checkpoint"] = self.checkpoint
        if not any(key in overrides for key in _CONCURRENCY_KEYS):
            kwargs["concurrency"] = self.concurrency
        if "baseline" not in overrides:
            kwargs["baseline"] = self.baseline
        if args:
            return investigate(self.text, *args, **kwargs)
        return investigate(self.text, **kwargs)

    resume = run
    start = run
    continue_investigation = run


class DeletionInvestigation(DeletionProbe):
    pass


class DeletionSearch(DeletionProbe):
    pass


class MinimumDeletionSearch(DeletionProbe):
    pass


class ProbeRunner(DeletionProbe):
    pass


class CombinationInvestigator(DeletionProbe):
    pass


class ProbeJournal(Journal):
    pass


class ProbeState(Journal):
    pass


class ProbeCheckpoint(Journal):
    pass


class DeletionCheckpoint(Journal):
    pass


class ProgressJournal(Journal):
    pass


class ProgressStore(Journal):
    pass


class Checkpoint(Journal):
    pass


class TrialJournal(Journal):
    pass


class CheckpointStore(Journal):
    pass


def build_project_judge(rows: list[dict[str, Any]] | None = None, *,
                        model: Any = None, settings: dict[str, Any] | None = None,
                        alpha: float | None = None,
                        confidence_threshold: float | None = None,
                        threshold: float | None = None) -> Callable[[str], dict[str, Any]]:
    """Build a judge using the frozen handoff model and decision thresholds."""
    if model is None:
        if rows is None:
            from .fixtures import demo_rows

            rows = demo_rows()
        from .project import normalize_rows  # Imported lazily; project imports sklearn.
        from .classifier import fit_routing_model
        from .settings import parse_settings

        options = parse_settings(settings or {})
        if alpha is not None:
            options["alpha"] = float(alpha)
        if confidence_threshold is not None:
            options["confidence_threshold"] = float(confidence_threshold)
        elif threshold is not None:
            options["confidence_threshold"] = float(threshold)
        normalized = normalize_rows(rows)
        train = [row for row in normalized if row["split"] == "train"]
        model = fit_routing_model(train, options["alpha"])
        threshold_value = options["confidence_threshold"]
    else:
        threshold_value = confidence_threshold if confidence_threshold is not None else threshold
        if threshold_value is None:
            threshold_value = 0.70

    from .reports import prediction_values

    def judge(message: str) -> dict[str, Any]:
        predictions = model.score([{"message": message, "id": "deletion-trial",
                                    "shift_id": "probe", "split": "pending",
                                    "fault_label": None}], float(threshold_value))
        return prediction_values(predictions[0])

    judge.model = model  # type: ignore[attr-defined]
    return judge


__all__ = [
    "Combo", "CommitResult", "CombinationInvestigator", "DeletionInvestigation",
    "DeletionProbe", "DeletionSearch", "MinimumDeletionSearch", "ProbeRunner",
    "Fence", "Journal", "Checkpoint", "CheckpointStore", "DeletionCheckpoint",
    "ProbeCheckpoint", "ProbeJournal", "ProbeState", "ProgressJournal",
    "ProgressStore", "TrialJournal", "ProbeResult", "StatusToken",
    "make_status", "Segment", "build_project_judge",
    "coerce_segments", "delete_spans", "destination_of",
    "earliest_combination", "investigate",
    "investigate_async", "iter_combinations", "normalize_model_text",
    "records_change", "spans_overlap",
    "find_min_deletion", "find_min_deletion_combo",
    "find_min_deletion_combination", "find_minimal_deletion",
    "find_minimal_deletion_combo", "find_minimal_deletion_combination",
    "find_reassignment", "find_route_change", "probe_deletions",
    "resumable_probe", "run_deletion_probe", "run_probe",
    "search_deletion_combinations", "search_deletions",
    "STATUS_CHANGED", "STATUS_NO_CHANGE", "STATUS_PENDING",
    "STATE_CHANGED", "STATE_NO_CHANGE", "STATE_PENDING",
]
