"""Run a resumable minimum-deletion probe for one pending repair ticket.

Example:
    python -m scripts.probe_deletions \
      --ticket-id SR-P01-05 \
      --marks '[[2, 3], [6, 13]]' \
      --trial-limit 20 \
      --state /tmp/deletion-probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.domain.deletion_probe import build_project_judge, investigate
from src.domain.fixtures import demo_rows
from src.utils.csv_files import read_rows
from src.domain.settings import COLUMNS


def _load_marks(value: str | None, path: str | None, ticket_id: str) -> list[Any]:
    if path:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    elif value:
        candidate = Path(value)
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
        else:
            payload = json.loads(value)
    else:
        raise SystemExit("必须通过 --marks 或 --marks-file 提供圈出片段")

    if isinstance(payload, dict):
        if ticket_id in payload:
            payload = payload[ticket_id]
        elif "marks" in payload:
            payload = payload["marks"]
        elif "segments" in payload:
            payload = payload["segments"]
        else:
            raise SystemExit("marks JSON 对象须包含工单号键或 marks/segments 字段")
    if not isinstance(payload, list):
        raise SystemExit("圈出片段须为数组")
    return payload


def _load_rows(csv_path: str | None) -> list[dict[str, Any]]:
    if not csv_path:
        return demo_rows()
    text = Path(csv_path).read_text(encoding="utf-8-sig")
    return read_rows(text, COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="查找改变冰鞋分站的最少删段组合")
    parser.add_argument("--csv", help="台账 CSV；缺省使用确定性演示台账")
    parser.add_argument("--ticket-id", required=True, help="待修工单号")
    parser.add_argument("--marks", help="圈出片段 JSON，或指向 JSON 文件的路径")
    parser.add_argument("--marks-file", help="圈出片段 JSON 文件")
    parser.add_argument("--state", "--checkpoint", dest="state", help="断点进度 JSON 文件")
    parser.add_argument("--trial-limit", "--limit", type=int, default=None, help="本次开查/续查的新试判上限")
    parser.add_argument("--concurrency", "--workers", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--report", help="把完整 JSON 结果写入该文件")
    args = parser.parse_args(argv)

    rows = _load_rows(args.csv)
    ticket_id = args.ticket_id.strip().upper()
    ticket = next((row for row in rows if str(row["id"]).strip().upper() == ticket_id), None)
    if ticket is None:
        raise SystemExit(f"找不到工单 {ticket_id}")
    marks = _load_marks(args.marks, args.marks_file, ticket_id)
    judge = build_project_judge(rows, alpha=args.alpha, confidence_threshold=args.threshold)

    result = investigate(
        ticket["message"], marks, judge,
        trial_limit=args.trial_limit,
        checkpoint=args.state or {},
        concurrency=args.concurrency,
        baseline=judge(ticket["message"])["station"],
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if args.report:
        Path(args.report).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["status"] != "pending_continuation" else 2


if __name__ == "__main__":
    sys.exit(main())
