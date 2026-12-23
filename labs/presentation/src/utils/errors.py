"""Custom exception hierarchy for L0 Foundation."""

from typing import Any, Optional


class ProjectError(Exception):
    """Base exception for all project domain and pipeline errors."""


class ConfigError(ProjectError):
    """Raised when configuration loading or validation fails."""


class DataSourceError(ProjectError):
    """Raised when retrieving data from an external source fails or returns empty."""


class SchemaMismatchError(ProjectError):
    """Raised when incoming data or request payload violates the expected schema."""


class DataQualityError(ProjectError):
    """Raised when data violates quality invariants (NaN, duplicates, invalid range)."""


class ReviewRequiredError(ProjectError):
    """Raised when an operation requires explicit policy or human approval first."""


class InsufficientSamplesError(ProjectError):
    """Raised when sample count is insufficient for splitting or window construction."""


class LeakageError(ProjectError):
    """Raised when data leakage invariants are violated (split crossing, fit outside train)."""


DataLeakageError = LeakageError


class NonFiniteLossError(ProjectError):
    """Raised when training loss or gradients become NaN or Inf."""


class ArtifactMissingError(ProjectError):
    """Raised when required artifacts (checkpoints, scalers, manifests) are missing."""


class ShapeError(ProjectError):
    """Raised when tensor or array shapes do not match the expected contract."""

    def __init__(self, expected: Any, actual: Any, message: Optional[str] = None) -> None:
        msg = message or f"Shape mismatch: expected {expected}, got {actual}"
        super().__init__(msg)
        self.expected = expected
        self.actual = actual


class ModelNotFittedError(ProjectError):
    """Raised when attempting inference or transform on an unfitted model or scaler."""


class ConvergenceError(ProjectError):
    """Raised when optimization or statistical fitting fails to converge."""


class BudgetExceededError(ProjectError):
    """Raised when hyperparameter search or execution exceeds its configured budget."""
