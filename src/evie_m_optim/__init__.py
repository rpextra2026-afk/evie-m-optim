"""EVIE-M: objective-progress-preserving projected Adam."""
from .optimizer import ProjectedAdam
from .gate import gate

EvieM = ProjectedAdam
EvieMOptimizer = ProjectedAdam
__version__ = "0.1.0"
__all__ = ["EvieM", "EvieMOptimizer", "ProjectedAdam", "gate"]
