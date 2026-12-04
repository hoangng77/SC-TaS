"""Shared-Covariance Track-and-Stop (SC-TaS): active hypothesis identification with an unknown
process-noise covariance shared by all controllers."""
from .models import make_model, make_s1
from .plants import PLANTS, make_plant
from .simulator import Truth, box_center_truth
from .runner import run_trial
from .rules import run

__version__ = "1.0.0"

__all__ = ["make_model", "make_s1", "PLANTS", "make_plant", "Truth", "box_center_truth", "run_trial", "run"]
