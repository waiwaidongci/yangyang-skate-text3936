"""Compatibility alias for the deletion probe domain module."""

from .deletion_probe import *  # noqa: F401,F403
from . import deletion_probe as _core
from .deletion_probe import (  # noqa: F401
    CheckpointStore,
    Combo,
    DeletionInvestigation,
    DeletionProbe,
    Journal,
    ProbeJournal,
    ProbeResult,
    Segment,
    build_project_judge,
    investigate,
)

globals().update({name: value for name, value in vars(_core).items() if not name.startswith("__")})

# Extra descriptive aliases used by task callers.
run_search = investigate
search = investigate
probe = investigate
find_best = investigate
find_best_combination = investigate
find_minimum = investigate
find_minimum_deletion = investigate
find_minimum_deletion_combination = investigate
minimum_deletion_combo = investigate
minimum_deletion_combination = investigate
solve = investigate
run = investigate
