"""Phase 3 meta-learning, baselines, evaluation metrics, diagnostics, and plotting."""

from qml_model_selection.meta_learning.baselines import (
    evaluate_oracle,
    evaluate_random_analytical,
    fit_predict_metaknn_nested,
    predict_single_best_solver,
)
from qml_model_selection.meta_learning.dataset_builder import (
    MetaDatasetBundle,
    build_design_matrices,
    load_meta_table,
)
from qml_model_selection.meta_learning.evaluation import (
    compare_recommenders_by_family,
    compute_dataset_ranking_metrics,
    holm_bonferroni_adjust,
    rank_configurations,
)
from qml_model_selection.meta_learning.recommenders import (
    build_ridge_interaction_matrix,
    run_full_meta_experiment,
    run_nested_group_cv,
    run_zero_shot_external,
)

__all__ = [
    "MetaDatasetBundle",
    "build_design_matrices",
    "build_ridge_interaction_matrix",
    "compare_recommenders_by_family",
    "compute_dataset_ranking_metrics",
    "evaluate_oracle",
    "evaluate_random_analytical",
    "fit_predict_metaknn_nested",
    "holm_bonferroni_adjust",
    "load_meta_table",
    "predict_single_best_solver",
    "rank_configurations",
    "run_full_meta_experiment",
    "run_nested_group_cv",
    "run_zero_shot_external",
]
