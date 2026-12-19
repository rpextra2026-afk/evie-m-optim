"""Canonical Evie-M (projected Adam output). Historical Riccati v1 is archived."""
try:
    from .revision.current_projected.optimizer import ProjectedAdam
    from .revision.current_projected.gate import gate
except ImportError:
    from revision.current_projected.optimizer import ProjectedAdam
    from revision.current_projected.gate import gate
EvieM = ProjectedAdam
__all__ = ["EvieM", "ProjectedAdam", "gate"]
