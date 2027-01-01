"""PLACE: Pretrained LAtent Coordinate Estimation, a foundation model for dimension reduction."""

from .place import fit, reduce, Result

__version__ = "1.0.0"
__all__ = ["fit", "reduce", "Result"]
