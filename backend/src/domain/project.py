"""Domain entry points used by the API, seed command and background worker."""

from .classifier import fit_routing_model
from .evaluation import evaluate_holdout
from .fixtures import demo_rows
from .records import normalize_rows
from .reports import holdout_by_label, holdout_by_shift, holdout_predictions, pending_routes, training_profile
from .settings import SPEC, parse_settings

__all__ = ["SPEC", "demo_rows", "normalize_rows", "analyze"]


def analyze(rows: list[dict], settings: dict | None = None, **kwargs) -> dict:
    raw_settings = dict(settings or {})
    probe_options = _extract_probe_settings(raw_settings)
    options = parse_settings(raw_settings)
    probe_kwargs = {**probe_options, **kwargs}
    cohorts = {"train": [], "holdout": [], "pending": []}
    for row in sorted(normalize_rows(rows), key=lambda row: row["id"]):
        cohorts[row["split"]].append(row)
    train = cohorts["train"]
    model = fit_routing_model(train, options["alpha"])
    threshold = options["confidence_threshold"]
    holdout = model.score(cohorts["holdout"], threshold)
    pending = model.score(cohorts["pending"], threshold)
    by_shift, by_label, warnings = evaluate_holdout(holdout, model.baseline_label)
    overall = by_shift[0]
    manual = sum(entry.manual_reason is not None for entry in pending)
    if not pending:
        warnings.append("本次台账无待修工单，交接工位名单为空。")
    result = {
        "summary": (
            f"使用 {len({row['shift_id'] for row in train})} 个历史班次的 {len(train)} 条已确认工单拟合。"
            f"对 {len(by_shift) - 1} 个留出班次的 {len(holdout)} 条工单逐单盲测。"
            f"本班 {len(pending)} 条待修工单中，{len(pending) - manual} 条建议直达工位，{manual} 条待柜台补问。"
        ),
        "metrics": {
            "冻结词表大小": model.vocabulary_size,
            "留出模型准确率": round(overall["accuracy"], 6),
            "留出类别宏 F1": round(overall["macro_f1"], 6),
            "留出先验基线宏 F1": round(overall["baseline_macro_f1"], 6),
            "留出自动分站覆盖率": round(overall["auto_coverage"], 6),
            "待修人工分流数": manual,
        },
        "tables": [
            pending_routes(pending), holdout_by_shift(by_shift), holdout_by_label(by_label),
            holdout_predictions(holdout, model.baseline_label), training_profile(model),
        ],
        "warnings": warnings,
    }
    _attach_deletion_probes(result, pending, model, options, probe_kwargs)
    return result


def _extract_probe_settings(settings: dict) -> dict:
    """Remove investigation-only knobs before strict model setting validation."""
    strong = {
        "trial_limit": ("trial_limit", "max_trials", "max_trials_per_run", "trial_budget",
                        "max_judgments", "max_judgements", "试判上限"),
        "concurrency": ("concurrency", "max_concurrent", "concurrency_limit",
                        "max_workers", "worker_count"),
        "checkpoint": ("checkpoint", "probe_checkpoint", "journal", "checkpoint_journal",
                       "checkpoint_path", "state_path", "progress_path"),
        "ticket_id": ("ticket_id",),
        "deletion_probes": ("deletion_probes", "deletion_requests", "probe_requests"),
        "deletion_marks": ("deletion_marks", "circled_segments", "circled_fragments",
                           "marked_segments"),
    }
    broad = {
        "trial_limit": ("limit", "budget", "quota", "cap"),
        "concurrency": ("workers", "parallel"),
        "checkpoint": ("store", "progress", "state", "state_file", "progress_file", "path"),
        "ticket_id": ("id",),
        "deletion_probes": ("probes",),
        "deletion_marks": ("marks", "segments"),
    }
    indicator_keys = {
        "ticket_id", "deletion_probes", "deletion_requests", "probe_requests",
        "deletion_marks", "circled_segments", "circled_fragments", "marked_segments",
        "marks", "segments", "probes",
    }
    active_probe = any(key in settings for key in indicator_keys)
    extracted: dict = {}
    for target, keys in strong.items():
        for key in keys:
            if key in settings:
                extracted[target] = settings.pop(key)
                break
    if active_probe:
        for target, keys in broad.items():
            if target in extracted:
                continue
            for key in keys:
                if key in settings:
                    extracted[target] = settings.pop(key)
                    break
    return extracted


def _attach_deletion_probes(result: dict, pending: list, model, options: dict, kwargs: dict) -> None:
    """Optionally run resumable minimum-deletion probes requested by callers."""
    requests = kwargs.get("deletion_probes", kwargs.get("probes", kwargs.get("deletion_requests")))
    marks = kwargs.get("deletion_marks", kwargs.get("circled_segments", kwargs.get("marks")))
    if requests is None and marks is None:
        return

    from .deletion_probe import build_project_judge, investigate

    judge = build_project_judge(model=model, threshold=options["confidence_threshold"])
    by_id = {entry.ticket["id"]: entry.ticket for entry in pending}
    baseline_by_id = {entry.ticket["id"]: entry.station for entry in pending}
    output: dict[str, dict] = {}

    if isinstance(requests, dict):
        iterable = [{"ticket_id": ticket_id, "segments": spec} for ticket_id, spec in requests.items()]
    elif isinstance(requests, list):
        iterable = requests
    elif marks is not None:
        iterable = []
        if isinstance(marks, dict):
            for ticket_id, ticket_marks in marks.items():
                iterable.append({"ticket_id": ticket_id, "segments": ticket_marks})
        else:
            target = kwargs.get("ticket_id")
            if target is not None:
                iterable.append({"ticket_id": target, "segments": marks})
    else:
        iterable = []

    for request in iterable:
        if isinstance(request, str):
            ticket_id, segments, request_options = request, marks, {}
        else:
            request_options = dict(request)
            ticket_id = request_options.pop("ticket_id", request_options.pop("id", None))
            segments = request_options.pop("segments", request_options.pop("marks", marks))
        ticket_id = str(ticket_id).upper()
        ticket = by_id.get(ticket_id)
        if ticket is None:
            output[ticket_id] = {"status": "ticket_not_pending", "state": "无法探查",
                                 "note": f"待修分区中找不到工单 {ticket_id}。"}
            continue
        probe_options = {
            "trial_limit": kwargs.get("trial_limit", kwargs.get("probe_limit")),
            "checkpoint": kwargs.get("checkpoint", kwargs.get("probe_checkpoint")),
            "concurrency": kwargs.get("concurrency", 1),
            **request_options,
        }
        probe_options = {key: value for key, value in probe_options.items() if value is not None}
        output[ticket_id] = investigate(
            ticket["message"], segments, judge,
            baseline=baseline_by_id[ticket_id], **probe_options,
        )
    result["deletion_probes"] = output
    result["deletion_probe"] = next(iter(output.values()), None) if len(output) == 1 else output
