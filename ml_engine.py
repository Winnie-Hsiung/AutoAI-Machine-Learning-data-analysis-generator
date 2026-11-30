"""
Core 9-Model Machine Learning Analysis Engine (User-Only Web Edition).

Runs hyperparameter tuning and Repeated Stratified K-Fold cross-validation across
9 classification algorithms:
  1. XGBoost
  2. Gradient Boosting
  3. Random Forest
  4. Linear Discriminant Analysis (LDA)
  5. Logistic Regression
  6. Extra Trees
  7. Decision Tree
  8. K-Nearest Neighbors (KNN)
  9. Support Vector Machine (SVM)

Outputs:
- Tuning training & test/validation CV accuracy on the training dataset
- Holdout test set accuracy & weighted One-vs-Rest ROC-AUC
- Final whole-dataset Repeated Stratified K-Fold CV accuracy & ROC-AUC
- Best hyperparameters & normalized feature importances
- All percentage values rounded to 2 decimal places (e.g., 20.45)
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None  # type: ignore
    HAS_XGBOOST = False


# Cloud-safe parallelism (avoids exceeding 1 GB RAM limits on free web hosting)
DEFAULT_N_JOBS = int(os.environ.get("ML_N_JOBS", str(min(2, os.cpu_count() or 1))))

# Optional domain-aware feature & target recognition (works on any tabular file too)
KNOWN_FEATURE_NAMES: List[str] = [
    "Length",
    "Average_Signal",
    "Hydrophobic_Ratio",
    "Polar_Ratio",
    "Positive_Charge_Ratio",
    "Negative_Charge_Ratio",
    "Glycine_Ratio",
    "Proline_Ratio",
    "Alanine_Count",
    "Cysteine_Count",
    "NGlyco_Motif_Count",
    "Molecular_Weight",
    "Isoelectric_Point",
    "Net_Charge_pH7",
    "Instability_Index",
    "Aliphatic_Index",
    "GRAVY",
    "Cysteine_Pairing_Ratio",
    "Nterminal_Methionine",
    "Tandem_Repeats",
    "Low_Complexity_Regions",
    "Known_Motif_Count",
    "Shannon_Entropy",
    "Sequence_Complexity",
]

KNOWN_TARGET_NAMES: List[str] = [
    "Phylogenetic_group",
    "Group",
    "Label",
    "Target",
    "Category",
    "class",
    "order",
    "family",
    "genus",
]

ALL_9_MODELS: List[str] = [
    "XGBoost",
    "Gradient Boosting",
    "Random Forest",
    "Linear Discriminant Analysis (LDA)",
    "Logistic Regression",
    "Extra Trees",
    "Decision Tree",
    "K-Nearest Neighbors (KNN)",
    "Support Vector Machine (SVM)",
]

MODEL_DESCRIPTIONS: Dict[str, str] = {
    "XGBoost": "Extreme Gradient Boosted Trees with L1/L2 regularization",
    "Gradient Boosting": "Stage-wise additive gradient boosted decision trees",
    "Random Forest": "Class-balanced ensemble of bootstrapped decision trees",
    "Linear Discriminant Analysis (LDA)": "Standardized linear discriminant projection with shrinkage tuning",
    "Logistic Regression": "Standardized class-balanced multinomial logistic classifier",
    "Extra Trees": "Class-balanced extremely randomized tree ensemble",
    "Decision Tree": "Single class-balanced CART decision tree",
    "K-Nearest Neighbors (KNN)": "Standardized distance/uniform nearest-neighbor classifier",
    "Support Vector Machine (SVM)": "Standardized RBF/Linear SVM (auto-scales for large datasets)",
}


@dataclass
class AnalysisConfig:
    target_column: str
    feature_columns: List[str]
    selected_models: List[str] = field(default_factory=lambda: list(ALL_9_MODELS))
    min_samples_per_class: int = 10
    test_size: float = 0.20
    use_smote: bool = True
    missing_strategy: str = "drop"  # "drop" or "median"
    tuning_mode: str = "fast"  # "fast" (RandomizedSearchCV) or "thorough" (GridSearchCV)
    tuning_cv: int = 3
    tuning_n_iter: int = 12
    cv_n_splits: int = 4
    cv_n_repeats: int = 4
    random_state: int = 16
    max_rows: Optional[int] = None
    xgb_early_stopping: bool = True
    n_jobs: int = DEFAULT_N_JOBS


@dataclass
class ModelResult:
    model_name: str
    description: str
    status: str  # "OK" or "ERROR"
    error_message: str = ""
    tuning_best_cv_acc: Optional[float] = None
    tuning_train_cv_acc: Optional[float] = None
    tuning_train_cv_acc_sd: Optional[float] = None
    tuning_test_cv_acc: Optional[float] = None
    tuning_test_cv_acc_sd: Optional[float] = None
    holdout_test_acc: Optional[float] = None
    holdout_test_auc: Optional[float] = None
    whole_dataset_cv_acc: Optional[float] = None
    whole_dataset_cv_acc_sd: Optional[float] = None
    whole_dataset_cv_auc: Optional[float] = None
    whole_dataset_cv_auc_sd: Optional[float] = None
    overfitting_gap: Optional[float] = None
    best_params: Dict[str, Any] = field(default_factory=dict)
    best_params_str: str = ""
    search_space: Dict[str, Any] = field(default_factory=dict)
    feature_importances: Dict[str, float] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    notes: str = ""


@dataclass
class AnalysisOutput:
    results: List[ModelResult]
    summary_df: pd.DataFrame
    hyperparams_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    metadata: Dict[str, Any]


def pct2(value: Optional[float]) -> Optional[float]:
    """Convert a 0-1 metric to percentage rounded to 2 decimal places (e.g., 20.45)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value) * 100.0, 2)


def create_sample_dataset(n_samples: int = 240, random_state: int = 42) -> pd.DataFrame:
    """Create a synthetic demo datasheet so browser visitors can test the app immediately."""
    feature_names = [
        "Length",
        "Hydrophobic_Ratio",
        "Polar_Ratio",
        "Molecular_Weight",
        "Isoelectric_Point",
        "Net_Charge_pH7",
        "Instability_Index",
        "Aliphatic_Index",
        "GRAVY",
        "Shannon_Entropy",
    ]
    X, y = make_classification(
        n_samples=n_samples,
        n_features=len(feature_names),
        n_informative=7,
        n_redundant=2,
        n_classes=3,
        weights=[0.45, 0.35, 0.20],
        class_sep=1.25,
        random_state=random_state,
    )
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(np.round(X, 4), columns=feature_names)
    # Give values realistic positive ranges where intuitive
    df["Length"] = np.round(np.abs(df["Length"] * 60 + 280), 1)
    df["Molecular_Weight"] = np.round(np.abs(df["Molecular_Weight"] * 6500 + 32000), 2)
    df["Isoelectric_Point"] = np.round(np.clip(df["Isoelectric_Point"] * 1.4 + 6.8, 3.0, 12.0), 2)
    df["Aliphatic_Index"] = np.round(np.clip(df["Aliphatic_Index"] * 12 + 80, 30, 140), 2)
    df["Shannon_Entropy"] = np.round(np.clip(df["Shannon_Entropy"] * 0.3 + 3.8, 1.5, 4.3), 3)

    label_map = {0: "Group_A", 1: "Group_B", 2: "Group_C"}
    df.insert(0, "Sample_ID", [f"SMP_{i + 1:04d}" for i in range(n_samples)])
    df.insert(1, "Group", [label_map[int(v)] for v in y])
    # Add tiny noise to ensure realism
    _ = rng
    return df


def detect_default_columns(df: pd.DataFrame) -> Tuple[Optional[str], List[str], List[str]]:
    """
    Auto-detect sensible default target and numeric feature columns.
    Returns (default_target, default_features, all_numeric_columns).
    """
    all_cols = list(df.columns)
    numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]

    matched_known_features = [c for c in KNOWN_FEATURE_NAMES if c in numeric_cols]

    default_target: Optional[str] = None
    lower_map = {c.lower(): c for c in all_cols}
    for cand in KNOWN_TARGET_NAMES:
        if cand in all_cols:
            default_target = cand
            break
        if cand.lower() in lower_map:
            default_target = lower_map[cand.lower()]
            break

    if default_target is None:
        cat_candidates = [
            c
            for c in all_cols
            if not pd.api.types.is_numeric_dtype(df[c])
            and 2 <= df[c].nunique(dropna=True) <= max(50, int(len(df) * 0.25))
        ]
        if cat_candidates:
            default_target = cat_candidates[-1]
        elif all_cols:
            default_target = all_cols[-1]

    if matched_known_features:
        default_features = [c for c in matched_known_features if c != default_target]
    else:
        id_like = {"id", "sample_id", "geneid", "accession", "uniprotid", "kegg_id", "index"}
        default_features = [
            c
            for c in numeric_cols
            if c != default_target and c.strip().lower() not in id_like
        ]
        if not default_features:
            default_features = [c for c in numeric_cols if c != default_target]

    return default_target, default_features, numeric_cols


def safe_roc_auc_from_proba(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_classes: Optional[np.ndarray] = None,
) -> float:
    """Compute ROC-AUC safely for binary & multiclass targets, even if a fold misses a class."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    if y_proba.ndim == 1:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(roc_auc_score(y_true, y_proba))

    n_cols = y_proba.shape[1]
    model_classes = (
        np.arange(n_cols) if model_classes is None else np.asarray(model_classes)
    )
    present_classes = np.unique(y_true)
    if len(present_classes) < 2:
        return np.nan

    if len(model_classes) == 2 and n_cols == 2:
        pos_class = model_classes[1]
        y_bin = (y_true == pos_class).astype(int)
        return float(roc_auc_score(y_bin, y_proba[:, 1]))

    if len(present_classes) == len(model_classes) and np.array_equal(
        np.sort(present_classes), np.sort(model_classes)
    ):
        return float(
            roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="weighted",
                labels=model_classes,
            )
        )

    common = np.intersect1d(present_classes, model_classes)
    if len(common) < 2:
        return np.nan

    mask = np.isin(y_true, common)
    y_sub = y_true[mask]
    col_idx = [int(np.where(model_classes == c)[0][0]) for c in common]
    proba_sub = y_proba[mask][:, col_idx]
    row_sums = proba_sub.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    proba_norm = proba_sub / row_sums

    if len(common) == 2:
        y_bin = (y_sub == common[1]).astype(int)
        return float(roc_auc_score(y_bin, proba_norm[:, 1]))

    return float(
        roc_auc_score(
            y_sub,
            proba_norm,
            multi_class="ovr",
            average="weighted",
            labels=common,
        )
    )


def _make_safe_auc_scorer():
    def _scorer(estimator, X, y_true):
        if hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(X)
            classes = getattr(estimator, "classes_", None)
            if classes is None and hasattr(estimator, "steps"):
                classes = getattr(estimator.steps[-1][1], "classes_", None)
            return safe_roc_auc_from_proba(y_true, proba, classes)
        return np.nan

    return _scorer


def _strip_param_prefixes(params: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for k, v in params.items():
        clean_k = k
        for prefix in ("clf__estimator__", "clf__"):
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix) :]
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        cleaned[clean_k] = v
    return cleaned


def _format_params(params: Dict[str, Any]) -> str:
    if not params:
        return "Default"
    parts = []
    for k, v in params.items():
        parts.append(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}")
    return ", ".join(parts)


def _format_search_space(param_grid: Any) -> Dict[str, Any]:
    if isinstance(param_grid, dict):
        return _strip_param_prefixes(param_grid)
    if isinstance(param_grid, list):
        merged: Dict[str, List[Any]] = {}
        for sub in param_grid:
            for k, vals in _strip_param_prefixes(sub).items():
                existing = merged.setdefault(k, [])
                for val in vals:
                    if val not in existing:
                        existing.append(val)
        return merged
    return {}


def _extract_feature_importances(
    estimator: Any, feature_names: List[str]
) -> Dict[str, float]:
    inner = estimator
    if isinstance(estimator, Pipeline):
        inner = estimator.steps[-1][1]
    if isinstance(inner, CalibratedClassifierCV) and getattr(
        inner, "calibrated_classifiers_", None
    ):
        inner = inner.calibrated_classifiers_[0].estimator

    raw: Optional[np.ndarray] = None
    if hasattr(inner, "feature_importances_"):
        raw = np.asarray(inner.feature_importances_, dtype=float)
    elif hasattr(inner, "coef_"):
        coef = np.asarray(inner.coef_, dtype=float)
        raw = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw is None or len(raw) != len(feature_names):
        return {}

    total = float(np.sum(np.abs(raw)))
    if total <= 0:
        return {f: 0.0 for f in feature_names}
    norm = (np.abs(raw) / total) * 100.0
    return {f: round(float(val), 2) for f, val in zip(feature_names, norm)}


def _build_model_spec(
    model_name: str,
    num_classes: int,
    n_train_samples: int,
    random_state: int,
    tuning_mode: str,
) -> Tuple[Any, Any, str]:
    is_binary = num_classes == 2
    fast = tuning_mode == "fast"

    if model_name == "XGBoost":
        if HAS_XGBOOST:
            xgb_kwargs: Dict[str, Any] = {
                "random_state": random_state,
                "n_jobs": 1,
                "tree_method": "hist",
            }
            if is_binary:
                xgb_kwargs["objective"] = "binary:logistic"
                xgb_kwargs["eval_metric"] = "logloss"
            else:
                xgb_kwargs["objective"] = "multi:softprob"
                xgb_kwargs["num_class"] = num_classes
                xgb_kwargs["eval_metric"] = "mlogloss"

            est = XGBClassifier(**xgb_kwargs)
            grid = {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 4, 5],
                "min_child_weight": [3, 5, 7],
                "subsample": [0.8, 0.9],
                "colsample_bytree": [0.7, 0.8, 0.9],
                "reg_alpha": [0.0, 0.1],
                "reg_lambda": [1.0, 1.5],
            }
            return est, grid, "XGBClassifier (hist)"
        est = HistGradientBoostingClassifier(random_state=random_state)
        grid = {
            "max_iter": [50, 100, 150],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5, 7],
            "l2_regularization": [0.0, 1.0],
        }
        return est, grid, "HistGradientBoostingClassifier"

    if model_name == "Gradient Boosting":
        est = GradientBoostingClassifier(random_state=random_state)
        grid = (
            {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [3, 5],
                "subsample": [0.8, 1.0],
            }
            if fast
            else {
                "n_estimators": [100, 200],
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            }
        )
        return est, grid, "GradientBoostingClassifier"

    if model_name == "Random Forest":
        est = RandomForestClassifier(
            random_state=random_state, class_weight="balanced", n_jobs=1
        )
        grid = {
            "n_estimators": [100, 200] if fast else [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "bootstrap": [True, False],
        }
        return est, grid, "RandomForestClassifier (class_weight='balanced')"

    if model_name == "Linear Discriminant Analysis (LDA)":
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis()),
            ]
        )
        grid = [
            {"clf__solver": ["svd"], "clf__shrinkage": [None]},
            {
                "clf__solver": ["lsqr", "eigen"],
                "clf__shrinkage": ["auto", 0.0, 0.1, 0.3, 0.5],
            },
        ]
        return est, grid, "StandardScaler + LinearDiscriminantAnalysis"

    if model_name == "Logistic Regression":
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        grid = {
            "clf__C": [0.01, 0.1, 1.0, 10.0, 50.0],
            "clf__solver": ["lbfgs"],
        }
        return est, grid, "StandardScaler + LogisticRegression"

    if model_name == "Extra Trees":
        est = ExtraTreesClassifier(
            random_state=random_state, class_weight="balanced", n_jobs=1
        )
        grid = {
            "n_estimators": [100, 200] if fast else [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
        }
        return est, grid, "ExtraTreesClassifier (class_weight='balanced')"

    if model_name == "Decision Tree":
        est = DecisionTreeClassifier(
            random_state=random_state, class_weight="balanced"
        )
        grid = {
            "criterion": ["gini", "entropy"],
            "max_depth": [5, 10, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
        return est, grid, "DecisionTreeClassifier (class_weight='balanced')"

    if model_name == "K-Nearest Neighbors (KNN)":
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_jobs=1)),
            ]
        )
        max_k = max(3, min(15, n_train_samples // 5))
        k_candidates = [k for k in [3, 5, 7, 11, 15] if k <= max_k] or [3]
        grid = {
            "clf__n_neighbors": k_candidates,
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"],
        }
        return est, grid, "StandardScaler + KNeighborsClassifier"

    if model_name == "Support Vector Machine (SVM)":
        if n_train_samples <= 4000:
            est = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            probability=True,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            grid = {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto"],
            }
            return est, grid, "StandardScaler + SVC(probability=True)"
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            class_weight="balanced",
                            random_state=random_state,
                            max_iter=2000,
                        ),
                        cv=3,
                    ),
                ),
            ]
        )
        grid = {"clf__estimator__C": [0.01, 0.1, 1.0, 10.0]}
        return (
            est,
            grid,
            "StandardScaler + Calibrated LinearSVC (>4,000 train rows)",
        )

    raise ValueError(f"Unknown model name: {model_name}")


def prepare_dataset(
    df: pd.DataFrame, config: AnalysisConfig
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    LabelEncoder,
    Dict[str, Any],
]:
    if config.target_column not in df.columns:
        raise ValueError(f"Target column '{config.target_column}' not found.")

    missing_feats = [f for f in config.feature_columns if f not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing feature columns: {missing_feats}")
    if not config.feature_columns:
        raise ValueError("Please select at least one numeric feature column.")

    work = df[[config.target_column] + config.feature_columns].copy()
    original_rows = len(work)

    work = work.dropna(subset=[config.target_column])
    work[config.target_column] = work[config.target_column].astype(str).str.strip()
    work = work[work[config.target_column] != ""]

    for col in config.feature_columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if config.missing_strategy == "median":
        for col in config.feature_columns:
            med = work[col].median()
            work[col] = work[col].fillna(0.0 if pd.isna(med) else med)
    else:
        work = work.dropna(subset=config.feature_columns)

    rows_after_na = len(work)

    counts = work[config.target_column].value_counts()
    valid_classes = counts[counts >= config.min_samples_per_class].index
    removed_classes = counts[counts < config.min_samples_per_class].index.tolist()
    work = work[work[config.target_column].isin(valid_classes)].copy()

    if len(work) == 0:
        raise ValueError(
            f"No samples remain after filtering classes with >= {config.min_samples_per_class} samples."
        )

    was_subsampled = False
    if config.max_rows is not None and len(work) > config.max_rows:
        n_classes_now = work[config.target_column].nunique()
        if config.max_rows >= n_classes_now * 2:
            work, _ = train_test_split(
                work,
                train_size=config.max_rows,
                stratify=work[config.target_column],
                random_state=config.random_state,
            )
            was_subsampled = True

    X_all = work[config.feature_columns].to_numpy(dtype=float)
    y_raw = work[config.target_column].to_numpy()

    le = LabelEncoder()
    y_all = le.fit_transform(y_raw)
    num_classes = len(le.classes_)
    if num_classes < 2:
        raise ValueError(
            f"Only {num_classes} valid class remaining after filtering (>= {config.min_samples_per_class} samples). Need at least 2 classes."
        )

    class_counts_filtered = {
        str(le.classes_[k]): int(v) for k, v in sorted(Counter(y_all).items())
    }

    min_class_total = min(Counter(y_all).values())
    if min_class_total >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all,
            y_all,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=y_all,
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all,
            y_all,
            test_size=config.test_size,
            random_state=config.random_state,
        )

    train_counts_before = {
        str(le.classes_[k]): int(v) for k, v in sorted(Counter(y_train).items())
    }

    smote_applied = False
    smote_note = "Disabled"
    if config.use_smote:
        min_train_class = min(Counter(y_train).values())
        if min_train_class >= 2:
            k_neighbors = max(1, min(5, min_train_class - 1))
            try:
                smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                X_train, y_train = smote.fit_resample(X_train, y_train)
                smote_applied = True
                smote_note = f"Applied (k_neighbors={k_neighbors})"
            except Exception as exc:
                smote_note = f"Skipped ({exc})"
        else:
            smote_note = "Skipped (min train class size < 2)"

    train_counts_after = {
        str(le.classes_[k]): int(v) for k, v in sorted(Counter(y_train).items())
    }

    min_all_class = min(Counter(y_all).values())
    min_tr_class = min(Counter(y_train).values())
    effective_cv_splits = max(2, min(config.cv_n_splits, min_all_class, min_tr_class))
    effective_tuning_cv = max(2, min(config.tuning_cv, min_tr_class))

    metadata: Dict[str, Any] = {
        "original_rows": original_rows,
        "rows_after_missing_handling": rows_after_na,
        "rows_after_class_filtering": len(work),
        "was_subsampled": was_subsampled,
        "target_column": config.target_column,
        "n_features": len(config.feature_columns),
        "feature_columns": list(config.feature_columns),
        "n_classes": num_classes,
        "classes": [str(c) for c in le.classes_],
        "removed_classes_count": len(removed_classes),
        "min_samples_per_class": config.min_samples_per_class,
        "class_counts_filtered": class_counts_filtered,
        "train_samples_before_smote": sum(train_counts_before.values()),
        "train_samples_after_smote": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "train_counts_before_smote": train_counts_before,
        "train_counts_after_smote": train_counts_after,
        "smote_applied": smote_applied,
        "smote_note": smote_note,
        "test_size": config.test_size,
        "tuning_mode": config.tuning_mode,
        "effective_tuning_cv": effective_tuning_cv,
        "effective_cv_splits": effective_cv_splits,
        "cv_n_repeats": config.cv_n_repeats,
        "random_state": config.random_state,
    }

    return X_all, y_all, X_train, X_test, y_train, y_test, le, metadata


def _evaluate_single_model(
    model_name: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    config: AnalysisConfig,
    effective_tuning_cv: int,
    effective_cv_splits: int,
) -> ModelResult:
    t0 = time.perf_counter()
    desc = MODEL_DESCRIPTIONS.get(model_name, "")

    try:
        base_est, param_grid, notes = _build_model_spec(
            model_name=model_name,
            num_classes=num_classes,
            n_train_samples=len(y_train),
            random_state=42,
            tuning_mode=config.tuning_mode,
        )
        search_space = _format_search_space(param_grid)
        total_combos = len(ParameterGrid(param_grid))

        if config.tuning_mode == "fast" and total_combos > config.tuning_n_iter:
            search = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=param_grid,
                n_iter=config.tuning_n_iter,
                scoring="accuracy",
                cv=effective_tuning_cv,
                n_jobs=config.n_jobs,
                random_state=42,
                refit=True,
                error_score="raise",
            )
            search_note = f"RandomizedSearchCV ({config.tuning_n_iter}/{total_combos} combos, {effective_tuning_cv}-fold)"
        else:
            search = GridSearchCV(
                estimator=base_est,
                param_grid=param_grid,
                scoring="accuracy",
                cv=effective_tuning_cv,
                n_jobs=config.n_jobs,
                refit=True,
                error_score="raise",
            )
            search_note = f"GridSearchCV ({total_combos} combos, {effective_tuning_cv}-fold)"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)

        best_est = search.best_estimator_
        best_params_clean = _strip_param_prefixes(search.best_params_)
        tuning_best_cv = float(search.best_score_)

        cv_estimator = clone(best_est)
        if (
            model_name == "XGBoost"
            and HAS_XGBOOST
            and config.xgb_early_stopping
            and min(Counter(y_train).values()) >= 5
        ):
            try:
                X_tr_es, X_val_es, y_tr_es, y_val_es = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
                )
                es_params = best_est.get_params().copy()
                es_params.pop("early_stopping_rounds", None)
                es_model = XGBClassifier(**es_params, early_stopping_rounds=10)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    es_model.fit(
                        X_tr_es,
                        y_tr_es,
                        eval_set=[(X_val_es, y_val_es)],
                        verbose=False,
                    )
                best_iter = getattr(es_model, "best_iteration", None)
                if best_iter is not None and best_iter >= 10:
                    best_params_clean["early_stopping_best_iteration"] = int(best_iter)
                    cv_params = best_est.get_params().copy()
                    cv_params["n_estimators"] = int(best_iter) + 1
                    cv_params.pop("early_stopping_rounds", None)
                    cv_estimator = XGBClassifier(**cv_params)
                    best_est = clone(cv_estimator).fit(X_train, y_train)
            except Exception:
                cv_estimator = clone(best_est)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred = best_est.predict(X_test)
            holdout_acc = float(accuracy_score(y_test, y_pred))
            holdout_auc = np.nan
            if hasattr(best_est, "predict_proba"):
                y_proba = best_est.predict_proba(X_test)
                classes = getattr(best_est, "classes_", None)
                if classes is None and hasattr(best_est, "steps"):
                    classes = getattr(best_est.steps[-1][1], "classes_", None)
                holdout_auc = safe_roc_auc_from_proba(y_test, y_proba, classes)

        rskf = RepeatedStratifiedKFold(
            n_splits=effective_cv_splits,
            n_repeats=config.cv_n_repeats,
            random_state=1,
        )
        auc_scorer = _make_safe_auc_scorer()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores_train = cross_validate(
                cv_estimator,
                X_train,
                y_train,
                scoring="accuracy",
                cv=rskf,
                n_jobs=config.n_jobs,
                return_train_score=True,
            )
            scores_whole = cross_validate(
                cv_estimator,
                X_all,
                y_all,
                scoring={"accuracy": "accuracy", "roc_auc": auc_scorer},
                cv=rskf,
                n_jobs=config.n_jobs,
                return_train_score=False,
            )

        tr_cv_train_mean = float(np.nanmean(scores_train["train_score"]))
        tr_cv_train_sd = float(np.nanstd(scores_train["train_score"]))
        tr_cv_test_mean = float(np.nanmean(scores_train["test_score"]))
        tr_cv_test_sd = float(np.nanstd(scores_train["test_score"]))

        whole_acc_mean = float(np.nanmean(scores_whole["test_accuracy"]))
        whole_acc_sd = float(np.nanstd(scores_whole["test_accuracy"]))
        whole_auc_vals = scores_whole["test_roc_auc"]
        whole_auc_mean = (
            float(np.nanmean(whole_auc_vals))
            if not np.all(np.isnan(whole_auc_vals))
            else np.nan
        )
        whole_auc_sd = (
            float(np.nanstd(whole_auc_vals))
            if not np.all(np.isnan(whole_auc_vals))
            else np.nan
        )

        overfitting_gap_pct = pct2(tr_cv_train_mean - whole_acc_mean)
        feat_imp = _extract_feature_importances(best_est, config.feature_columns)
        elapsed = round(time.perf_counter() - t0, 2)

        return ModelResult(
            model_name=model_name,
            description=desc,
            status="OK",
            tuning_best_cv_acc=pct2(tuning_best_cv),
            tuning_train_cv_acc=pct2(tr_cv_train_mean),
            tuning_train_cv_acc_sd=pct2(tr_cv_train_sd),
            tuning_test_cv_acc=pct2(tr_cv_test_mean),
            tuning_test_cv_acc_sd=pct2(tr_cv_test_sd),
            holdout_test_acc=pct2(holdout_acc),
            holdout_test_auc=pct2(holdout_auc),
            whole_dataset_cv_acc=pct2(whole_acc_mean),
            whole_dataset_cv_acc_sd=pct2(whole_acc_sd),
            whole_dataset_cv_auc=pct2(whole_auc_mean),
            whole_dataset_cv_auc_sd=pct2(whole_auc_sd),
            overfitting_gap=overfitting_gap_pct,
            best_params=best_params_clean,
            best_params_str=_format_params(best_params_clean),
            search_space=search_space,
            feature_importances=feat_imp,
            elapsed_seconds=elapsed,
            notes=f"{notes} | {search_note}",
        )

    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return ModelResult(
            model_name=model_name,
            description=desc,
            status="ERROR",
            error_message=str(exc),
            elapsed_seconds=elapsed,
        )


def build_result_tables(
    results: List[ModelResult], feature_columns: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "Model": r.model_name,
                "Status": r.status,
                "Tuning Train CV Accuracy (%)": r.tuning_train_cv_acc,
                "Tuning Train CV SD (%)": r.tuning_train_cv_acc_sd,
                "Tuning Test CV Accuracy (%)": r.tuning_test_cv_acc,
                "Tuning Test CV SD (%)": r.tuning_test_cv_acc_sd,
                "Holdout Test Accuracy (%)": r.holdout_test_acc,
                "Holdout Test AUC (%)": r.holdout_test_auc,
                "Whole Dataset CV Accuracy (%)": r.whole_dataset_cv_acc,
                "Whole Dataset CV Accuracy SD (%)": r.whole_dataset_cv_acc_sd,
                "Whole Dataset CV AUC (%)": r.whole_dataset_cv_auc,
                "Whole Dataset CV AUC SD (%)": r.whole_dataset_cv_auc_sd,
                "Overfitting Gap (%)": r.overfitting_gap,
                "Best Hyperparameters": r.best_params_str if r.status == "OK" else r.error_message,
                "Runtime (s)": r.elapsed_seconds,
                "Method / Tuning Details": r.notes or r.description,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty and "Whole Dataset CV Accuracy (%)" in summary_df.columns:
        summary_df = summary_df.sort_values(
            by=["Whole Dataset CV Accuracy (%)", "Whole Dataset CV AUC (%)"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)

    hp_rows = []
    for r in results:
        if r.status != "OK":
            hp_rows.append(
                {
                    "Model": r.model_name,
                    "Hyperparameter": "ERROR",
                    "Best Value": r.error_message,
                    "Search Space": "",
                    "Tuning Best CV Accuracy (%)": None,
                }
            )
            continue
        for param, best_val in r.best_params.items():
            hp_rows.append(
                {
                    "Model": r.model_name,
                    "Hyperparameter": param,
                    "Best Value": str(best_val),
                    "Search Space": str(r.search_space.get(param, "Early Stopping")),
                    "Tuning Best CV Accuracy (%)": r.tuning_best_cv_acc,
                }
            )
    hyperparams_df = pd.DataFrame(hp_rows)

    imp_data: Dict[str, Any] = {"Feature": list(feature_columns)}
    model_imp_cols = []
    for r in results:
        if r.status == "OK" and r.feature_importances:
            col_name = f"{r.model_name} (%)"
            imp_data[col_name] = [
                r.feature_importances.get(f, np.nan) for f in feature_columns
            ]
            model_imp_cols.append(col_name)

    feature_importance_df = pd.DataFrame(imp_data)
    if model_imp_cols:
        feature_importance_df["Mean Importance (%)"] = (
            feature_importance_df[model_imp_cols].mean(axis=1).round(2)
        )
        feature_importance_df = feature_importance_df.sort_values(
            by="Mean Importance (%)", ascending=False
        ).reset_index(drop=True)

    return summary_df, hyperparams_df, feature_importance_df


def run_ml_analysis(
    df: pd.DataFrame,
    config: AnalysisConfig,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
) -> AnalysisOutput:
    X_all, y_all, X_train, X_test, y_train, y_test, le, metadata = prepare_dataset(
        df, config
    )
    num_classes = len(le.classes_)
    models_to_run = [m for m in config.selected_models if m in ALL_9_MODELS]
    if not models_to_run:
        raise ValueError("Please select at least one model to run.")

    results: List[ModelResult] = []
    total = len(models_to_run)

    # In PyInstaller-frozen desktop apps, use threading backend to avoid spawning duplicate GUI processes
    backend_ctx = (
        joblib.parallel_backend("threading", n_jobs=config.n_jobs)
        if getattr(sys, "frozen", False)
        else nullcontext()
    )

    with backend_ctx:
        for idx, model_name in enumerate(models_to_run):
            if progress_callback:
                progress_callback(idx, total, model_name, f"Tuning & cross-validating {model_name}...")

            res = _evaluate_single_model(
                model_name=model_name,
                X_all=X_all,
                y_all=y_all,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                num_classes=num_classes,
                config=config,
                effective_tuning_cv=metadata["effective_tuning_cv"],
                effective_cv_splits=metadata["effective_cv_splits"],
            )
            results.append(res)

            if progress_callback:
                if (
                    res.status == "OK"
                    and res.whole_dataset_cv_acc is not None
                    and res.whole_dataset_cv_auc is not None
                ):
                    msg = (
                        f"Completed {model_name} — Whole CV Acc: {res.whole_dataset_cv_acc:.2f}%, "
                        f"AUC: {res.whole_dataset_cv_auc:.2f}%"
                    )
                else:
                    msg = f"Completed {model_name} ({res.status})"
                progress_callback(idx + 1, total, model_name, msg)

    summary_df, hyperparams_df, feature_importance_df = build_result_tables(
        results, config.feature_columns
    )

    return AnalysisOutput(
        results=results,
        summary_df=summary_df,
        hyperparams_df=hyperparams_df,
        feature_importance_df=feature_importance_df,
        metadata=metadata,
    )
