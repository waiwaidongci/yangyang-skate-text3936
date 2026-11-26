import json
import logging
import uuid

from sqlalchemy import select, update

from src.config.database import Session
from src.constants.workflow import RunStatus
from src.domain.project import analyze
from src.models.dataset import Dataset
from src.models.run import Run
from src.services.audit import record


def recover_jobs():
    with Session.begin() as session:
        session.execute(update(Run).where(Run.status == RunStatus.RUNNING)
                        .values(status=RunStatus.QUEUED, claim_token=None))
        # Keep the ORM path for dialects/tests that track loaded instances.
        for run in session.scalars(select(Run).where(Run.status == RunStatus.RUNNING)):
            run.status = RunStatus.QUEUED
            run.claim_token = None


def claim_with_token():
    """Claim one queued run and return its fencing token."""
    with Session.begin() as session:
        run = session.scalar(select(Run).where(Run.status == RunStatus.QUEUED)
                             .order_by(Run.id).limit(1).with_for_update(skip_locked=True))
        if run is None:
            return None
        token = uuid.uuid4().hex
        run.status = RunStatus.RUNNING
        run.claim_token = token
        dataset = session.get(Dataset, run.dataset_id)
        record(session, "run.started", run.id)
        return run.id, dataset.rows, run.settings, token


def claim():
    """Backward-compatible three-value claim entry point."""
    job = claim_with_token()
    return None if job is None else job[:3]


claim_job = claim_with_token
claim_run = claim_with_token


def execute(job):
    if len(job) == 4:
        run_id, rows, settings, token = job
    else:
        run_id, rows, settings = job
        token = None
    result = None
    error_message = None
    try:
        result = analyze(rows, settings)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except ValueError as error:
        result = None
        error_message = str(error)
    except Exception:
        logging.getLogger(__name__).exception("计算运行 %s 失败", run_id)
        result = None
        error_message = "计算遇到内部错误，请检查台账后重试。"

    with Session.begin() as session:
        statement = update(Run).where(Run.id == run_id)
        if token is not None:
            # A recovered run has a new token; this rejects late old-process writes.
            statement = statement.where(Run.claim_token == token, Run.status == RunStatus.RUNNING)
        else:
            statement = statement.where(Run.status == RunStatus.RUNNING)
        values = {
            "status": RunStatus.FAILED if error_message is not None else RunStatus.COMPLETED,
            "result": result,
            "error": error_message,
        }
        if token is not None:
            values["claim_token"] = None
        outcome = session.execute(statement.values(**values))
        if outcome.rowcount != 1:
            logging.getLogger(__name__).warning("运行 %s 的迟到提交未覆盖当前进度。", run_id)
            return
        record(session, "run." + values["status"], run_id)
