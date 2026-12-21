"""Classical and quantum binary classification models."""

from qml_model_selection.models.base import FoldEvaluationOutput, compute_binary_metrics
from qml_model_selection.models.classical import evaluate_classical_fold

__all__ = [
    "FoldEvaluationOutput",
    "compute_binary_metrics",
    "evaluate_classical_fold",
]
