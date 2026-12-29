"""Training data interface. Pass only SolverTask objects to a solver."""

from .loader import load_training_tasks
from .models import Demonstration, Grid, SolverTask

__all__ = ["Demonstration", "Grid", "SolverTask", "load_training_tasks"]
