"""Service-layer re-exports for resumable deletion investigations."""

from src.domain.deletion_probe import (  # noqa: F401
    CheckpointStore,
    DeletionInvestigation,
    DeletionProbe,
    Journal,
    ProbeJournal,
    investigate,
    investigate_async,
)

probe_deletions = investigate
start_investigation = investigate
resume_investigation = investigate

__all__ = [
    "CheckpointStore", "DeletionInvestigation", "DeletionProbe", "Journal",
    "ProbeJournal", "investigate", "investigate_async", "probe_deletions",
    "start_investigation", "resume_investigation",
]
