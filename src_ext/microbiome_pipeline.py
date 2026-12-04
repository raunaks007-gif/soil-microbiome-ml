"""Configurable Microbiome ML Pipeline supporting regression & classification.

Handles SILVA 138.1 multi-rank taxonomic aggregation, compositional transformations
(raw counts, relative abundance, log1p, zero-replaced CLR), prevalence filtering,
correlation pruning, univariate selection, optional PCA, stratified reference holdouts,
grouped unseen-study holdouts, Leave-One-Study-Out (LOSO) CV, and SHAP interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

from src.compositional import clr_transform
from src_ext.data_validation import detect_target_type
from src_ext.microbiome_harmonizer import (
    VERIFIED_MERGED_CSV_PATH,
    HierarchicalTaxonomicExtractor,
    build_and_save_verified_510_dataset,
    infer_feature_taxonomic_rank,
)
from src_ext.model_evaluation import (
    assess_model_reliability,
    compute_classification_metrics,
    compute_regression_metrics,
)
from src_ext.model_interpretation import (
    CorrelationPruner,
    _resolve_pipeline_feature_names,
    compute_feature_importance_df,
    compute_shap_summary_df,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NORMALIZATION_METHODS = ["log1p", "relative_abundance", "clr", "none"]

MICROBIOME_REGRESSION_MODELS = (
    [
        "ExtraTrees",
        "SVR",
        "RandomForest",
        "HistGradientBoosting",
        "ElasticNet",
        "Ridge",
        "PLSR",
        "Lasso",
        "LinearRegression",
        "DummyMean",
        "DummyMedian",
    ]
    + (["XGBoost"] if HAS_XGBOOST else [])
    + (["LightGBM"] if HAS_LIGHTGBM else [])
    + (["CatBoost"] if HAS_CATBOOST else [])
)

MICROBIOME_CLASSIFICATION_MODELS = [
    "RandomForest",
    "LogisticRegression",
    "ExtraTrees",
    "HistGradientBoosting",
    "GradientBoosting",
    "SVC",
    "DummyBaseline",
] + (["XGBoost"] if HAS_XGBOOST else [])


class PrevalenceFilter(BaseEstimator, TransformerMixin):
    """Fit-on-train filter dropping ultra-rare features present in < min_prevalence of train rows."""

    def __init__(
        self,
        min_prevalence: float = 0.10,
        min_keep: int = 4,
        higher_rank_only: bool = False,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.min_prevalence = min_prevalence
        self.min_keep = min_keep
        self.higher_rank_only = higher_rank_only
        self.feature_names = feature_names

    def fit(self, X: Any, y: Any = None) -> "PrevalenceFilter":
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] == 0:
            self.keep_mask_ = np.ones(arr.shape[1] if arr.ndim == 2 else 0, dtype=bool)
            return self
        prev = np.mean(np.abs(arr) > 0.0, axis=0)
        mask = prev >= float(self.min_prevalence)
        if self.higher_rank_only and self.feature_names is not None and len(self.feature_names) == arr.shape[1]:
            hr_mask = np.array(
                [
                    str(c).startswith(("phylum__", "class__", "order__", "family__", "ratio__", "eco__"))
                    for c in self.feature_names
                ],
                dtype=bool,
            )
            if np.any(mask & hr_mask):
                mask = mask & hr_mask
        if int(np.sum(mask)) < min(self.min_keep, arr.shape[1]):
            order = np.argsort(prev)[::-1]
            mask = np.zeros(arr.shape[1], dtype=bool)
            mask[order[: min(self.min_keep, arr.shape[1])]] = True
        self.keep_mask_ = mask
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr[:, self.keep_mask_]


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """Univariate feature selector that clamps k safely to available columns in each CV fold."""

    def __init__(self, score_func: Any = f_regression, k: int = 8) -> None:
        self.score_func = score_func
        self.k = k

    def fit(self, X: Any, y: Any) -> "SafeSelectKBest":
        arr = np.asarray(X, dtype=float)
        eff_k = max(1, min(int(self.k), arr.shape[1])) if arr.ndim == 2 else 1
        self.selector_ = SelectKBest(score_func=self.score_func, k=eff_k)
        self.selector_.fit(arr, y)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return self.selector_.transform(np.asarray(X, dtype=float))

    def get_support(self, indices: bool = False) -> np.ndarray:
        return self.selector_.get_support(indices=indices)


GUILD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "guild_n_fixers_pct": (
        "bradyrhizobium",
        "rhizobium",
        "mesorhizobium",
        "sinorhizobium",
        "ensifer",
        "azospirillum",
        "azotobacter",
        "frankia",
        "burkholderia",
    ),
    "guild_p_solubilizers_pct": (
        "pseudomonas",
        "bacillus",
        "paenibacillus",
        "enterobacter",
        "pantoea",
        "serratia",
    ),
    "guild_nitrifiers_pct": (
        "nitrospira",
        "nitrosomonas",
        "nitrosospira",
        "nitrolancea",
        "nitrososphaera",
        "nitrobacter",
    ),
    "guild_acidophiles_pct": (
        "acidibacter",
        "acidobacterium",
        "acidobacteriota",
        "acidobacteriae",
        "bryobacter",
        "granulicella",
        "solibacter",
        "edaphobacter",
        "koribacter",
    ),
    "guild_alkali_halotolerant_pct": (
        "halomonas",
        "marinobacter",
        "streptomyces",
        "rubrobacter",
        "arthrobacter",
        "nocardioides",
    ),
}

ECOLOGICAL_FEATURE_NAMES = [
    "eco_richness",
    "eco_shannon_diversity",
    "eco_simpson_diversity",
    "eco_evenness",
    *GUILD_KEYWORDS.keys(),
]


class EcologicalDiversityExtractor(BaseEstimator, TransformerMixin):
    """Row-wise dry-lab computation of alpha diversity and functional microbial guilds."""

    def __init__(self, feature_names: list[str] | tuple[str, ...] | None = None) -> None:
        self.feature_names = feature_names

    def fit(self, X: Any, y: Any = None) -> "EcologicalDiversityExtractor":
        names_low = [str(n).lower() for n in (self.feature_names or ())]
        self.non_neg_indices_ = [
            i for i, col in enumerate(names_low) if not col.startswith(("ratio__", "eco__", "eco_"))
        ]
        self.guild_indices_ = {
            gname: [i for i, col in enumerate(names_low) if any(k in col for k in keys)]
            for gname, keys in GUILD_KEYWORDS.items()
        }
        return self

    def transform(self, X: Any) -> np.ndarray:
        raw = np.asarray(X, dtype=float)
        if not hasattr(self, "guild_indices_"):
            self.fit(raw)
        nn_idx = getattr(self, "non_neg_indices_", list(range(raw.shape[1]))) or list(range(raw.shape[1]))
        arr = np.clip(raw[:, nn_idx], 0.0, None)
        n_rows = raw.shape[0]
        totals = np.sum(arr, axis=1, keepdims=True)
        safe_tot = np.where(totals <= 0.0, 1.0, totals)
        rel = arr / safe_tot

        richness = np.sum(arr > 0.0, axis=1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(rel > 0.0, np.log(rel), 0.0)
        shannon = -np.sum(rel * log_p, axis=1)
        simpson = 1.0 - np.sum(rel * rel, axis=1)
        evenness = np.where(richness > 1.0, shannon / np.log(np.maximum(richness, 2.0)), 0.0)

        cols = [richness, shannon, simpson, evenness]
        full_nn = np.clip(raw, 0.0, None)
        full_tot = np.where(np.sum(full_nn, axis=1, keepdims=True) <= 0.0, 1.0, np.sum(full_nn, axis=1, keepdims=True))
        full_rel = full_nn / full_tot
        for gname in GUILD_KEYWORDS:
            idxs = self.guild_indices_.get(gname, [])
            if idxs:
                g_pct = 100.0 * np.sum(full_rel[:, idxs], axis=1)
            else:
                g_pct = np.zeros(n_rows, dtype=float)
            cols.append(g_pct)

        return np.column_stack(cols)


def compute_microbiome_ecological_summary(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Return per-sample ecological diversity and beneficial guild shares DataFrame."""
    if not feature_cols:
        return pd.DataFrame()
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ext = EcologicalDiversityExtractor(feature_names=feature_cols).fit(X)
    vals = ext.transform(X)
    eco_df = pd.DataFrame(np.round(vals, 4), columns=ECOLOGICAL_FEATURE_NAMES, index=df.index)
    if "sample_id" in df.columns:
        eco_df.insert(0, "sample_id", df["sample_id"].values)
    return eco_df


class CompositionalNormalizer(BaseEstimator, TransformerMixin):
    """Apply compositional or count scaling safely row-wise while preserving pre-computed log-ratios."""

    def __init__(self, method: str = "clr", pseudocount: float = 0.5) -> None:
        self.method = method
        self.pseudocount = pseudocount

    def fit(self, X: Any, y: Any = None) -> "CompositionalNormalizer":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 2 and arr.shape[1] > 0:
            # Signed columns (min < -1e-6, e.g. ratio__*) are already on log-ratio scale
            self.abund_mask_ = np.nanmin(arr, axis=0) >= -1e-6
        else:
            self.abund_mask_ = np.ones(arr.shape[1] if arr.ndim == 2 else 0, dtype=bool)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if self.method == "none" or arr.size == 0:
            return arr
        mask = getattr(self, "abund_mask_", None)
        if mask is None or len(mask) != arr.shape[1]:
            mask = np.nanmin(arr, axis=0) >= -1e-6
        if not np.any(mask):
            return arr

        non_neg = np.clip(arr[:, mask], 0.0, None)
        if self.method == "relative_abundance":
            totals = np.sum(non_neg, axis=1, keepdims=True)
            totals = np.where(totals <= 0.0, 1.0, totals)
            arr[:, mask] = non_neg / totals
            return arr
        if self.method == "log1p":
            totals = np.sum(non_neg, axis=1, keepdims=True)
            # Only re-scale raw count tables (single-rank sum ~1e4); multi-rank rel1e4 tables already scaled
            if np.nanmax(non_neg) > 10000.5:
                safe_tot = np.where(totals <= 0.0, 1.0, totals)
                non_neg = (non_neg / safe_tot) * 10000.0
            elif np.nanmax(totals) <= 2.0 and np.nanmax(non_neg) <= 1.0:
                non_neg = non_neg * 10000.0
            arr[:, mask] = np.log1p(non_neg)
            return arr
        if self.method == "clr":
            df_tmp = pd.DataFrame(non_neg)
            arr[:, mask] = clr_transform(df_tmp, pseudocount=self.pseudocount).to_numpy(dtype=float)
            return arr
        raise ValueError(f"Unknown microbiome normalization method: {self.method}")


@dataclass
class MicrobiomeTrainResult:
    task_type: str
    model_name: str
    target_col: str
    normalization: str
    validation_method: str
    n_train: int
    n_test: int
    n_groups_train: int
    n_groups_test: int
    n_features_raw: int
    n_features_used: int
    train_metrics: dict[str, Any]
    cv_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    baseline_metrics: dict[str, Any]
    train_time_sec: float
    reliability_status: str
    predictions_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    shap_df: pd.DataFrame | None
    selected_taxa: list[str] = field(default_factory=list)
    excluded_cols: list[str] = field(default_factory=list)
    selection_method: str = ""
    feature_stability_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    error_by_study_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ood_summary: dict[str, Any] = field(default_factory=dict)
    cv_fold_scores: list[float] = field(default_factory=list)
    rmse_improvement_pct: float | None = None
    pca_explained_variance: float | None = None
    warnings: list[str] = field(default_factory=list)
    pipeline: Any = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)


def load_harmonized_510_dataframe() -> pd.DataFrame:
    """Load the verified 8-study 510-sample harmonized multi-rank soil microbiome dataset."""
    if not VERIFIED_MERGED_CSV_PATH.exists():
        merged, _ = build_and_save_verified_510_dataset()
        return merged
    return pd.read_csv(VERIFIED_MERGED_CSV_PATH)


def load_v1_cohort_dataframe(max_genera: int = 80) -> pd.DataFrame:
    """Load the bundled 5-study v1 microbiome cohort (top prevalent genera + metadata)."""
    counts_path = PROCESSED_DIR / "genus_counts.csv"
    meta_path = PROCESSED_DIR / "metadata.csv"
    counts = pd.read_csv(counts_path)
    meta = pd.read_csv(meta_path)

    id_col = "sample_id" if "sample_id" in counts.columns else counts.columns[0]
    counts = counts.set_index(id_col)
    meta_id = "sample_id" if "sample_id" in meta.columns else meta.columns[0]
    meta = meta.set_index(meta_id)
    common = counts.index.intersection(meta.index)
    counts = counts.loc[common]
    meta = meta.loc[common]

    prevalence = (counts > 0).mean(axis=0).sort_values(ascending=False)
    top_cols = prevalence.head(max_genera).index.tolist()
    keep_meta = [
        c
        for c in ["study_id", "pH", "SOC", "N", "P", "K", "EC", "crop", "country"]
        if c in meta.columns
    ]
    merged = pd.concat([meta[keep_meta], counts[top_cols]], axis=1).reset_index().copy()
    if "pH" in merged.columns and "ph_class" not in merged.columns:
        valid_ph = pd.to_numeric(merged["pH"], errors="coerce")
        q1, q2 = valid_ph.quantile([1 / 3, 2 / 3]).tolist()
        merged["ph_class"] = pd.cut(
            valid_ph,
            bins=[-np.inf, q1, q2, np.inf],
            labels=["Low", "Medium", "High"],
        ).astype("object")
    return merged


NON_MICROBIAL_METADATA_COLS = {
    "sample_id",
    "id",
    "study_id",
    "bioproject",
    "run_accession",
    "ph",
    "ph_class",
    "soil_health_class",
    "soc",
    "oc",
    "oc_pct",
    "n",
    "p",
    "k",
    "ec",
    "rainfall_mm",
    "temp_c",
    "yield",
    "latitude",
    "longitude",
    "lat",
    "lon",
    "moisture",
    "sand",
    "silt",
    "clay",
    "bulk_density",
    "site_id",
    "plot_id",
    "replicate_id",
    "read_depth",
    "total_reads",
    "sequencing_depth",
    "depth",
    "elev",
    "elevation",
    "country",
    "state",
    "crop",
    "ecosystem",
    "compartment",
    "rhizosphere_or_bulk",
    "platform",
    "primer_region",
    "taxonomy_db_original",
    "ph_method",
    "label_source",
    "notes",
}


def infer_microbiome_features(df: pd.DataFrame, target_col: str, group_col: str | None = None) -> list[str]:
    """Identify numeric microbial predictors excluding IDs, groups, sequencing depth, and soil chemistry."""
    exclude = {target_col}
    if group_col:
        exclude.add(group_col)
    for col in df.columns:
        low = str(col).lower().strip()
        if low in NON_MICROBIAL_METADATA_COLS:
            exclude.add(col)
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in exclude]


def _make_estimator(
    model_name: str,
    task_type: str,
    n_features: int,
    n_train: int = 100,
    random_state: int = 42,
) -> Any:
    large_cohort = n_train >= 180
    if task_type == "regression":
        if model_name == "DummyMean":
            return DummyRegressor(strategy="mean")
        if model_name == "DummyMedian":
            return DummyRegressor(strategy="median")
        if model_name == "LinearRegression":
            return LinearRegression()
        if model_name == "Ridge":
            return Ridge(alpha=80.0 if large_cohort else 120.0)
        if model_name == "ElasticNet":
            return ElasticNet(alpha=0.05 if large_cohort else 0.15, l1_ratio=0.5, max_iter=5000, random_state=random_state)
        if model_name == "Lasso":
            return Lasso(alpha=0.04 if large_cohort else 0.10, max_iter=5000, random_state=random_state)
        if model_name == "PLSR":
            n_comp = 4 if large_cohort else 2
            return PLSRegression(n_components=max(1, min(n_comp, n_features)))
        if model_name == "RandomForest":
            return RandomForestRegressor(
                n_estimators=300 if large_cohort else 150,
                max_depth=14 if large_cohort else 4,
                min_samples_leaf=2 if large_cohort else 6,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=1,
            )
        if model_name == "ExtraTrees":
            return ExtraTreesRegressor(
                n_estimators=350 if large_cohort else 150,
                max_depth=18 if large_cohort else 4,
                min_samples_leaf=2 if large_cohort else 6,
                max_features="sqrt" if not large_cohort else 0.5,
                random_state=random_state,
                n_jobs=1,
            )
        if model_name in ("HistGradientBoosting", "GradientBoosting"):
            if model_name == "HistGradientBoosting":
                return HistGradientBoostingRegressor(
                    max_iter=250 if large_cohort else 100,
                    max_depth=6 if large_cohort else 3,
                    learning_rate=0.05,
                    min_samples_leaf=5 if large_cohort else 8,
                    l2_regularization=1.0,
                    random_state=random_state,
                )
            return GradientBoostingRegressor(
                n_estimators=150 if large_cohort else 80,
                learning_rate=0.04,
                max_depth=4 if large_cohort else 2,
                min_samples_leaf=4 if large_cohort else 6,
                subsample=0.8,
                random_state=random_state,
            )
        if model_name == "SVR":
            return SVR(C=2.5 if large_cohort else 0.5, epsilon=0.08, kernel="rbf")
        if model_name == "XGBoost" and HAS_XGBOOST:
            return XGBRegressor(
                n_estimators=280 if large_cohort else 150,
                max_depth=5 if large_cohort else 3,
                learning_rate=0.05 if large_cohort else 0.04,
                min_child_weight=3 if large_cohort else 5,
                reg_lambda=3.0 if large_cohort else 5.0,
                subsample=0.8,
                colsample_bytree=0.7,
                random_state=random_state,
                n_jobs=1,
            )
        if model_name == "LightGBM" and HAS_LIGHTGBM:
            return LGBMRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=random_state, verbose=-1)
        if model_name == "CatBoost" and HAS_CATBOOST:
            return CatBoostRegressor(iterations=250, depth=5, learning_rate=0.05, random_seed=random_state, verbose=0)
        raise ValueError(f"Unsupported regression model: {model_name}")

    # Classification
    if model_name == "DummyBaseline":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "LogisticRegression":
        return LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=random_state)
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=random_state, n_jobs=1
        )
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=random_state, n_jobs=1
        )
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=random_state)
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=random_state
        )
    if model_name == "SVC":
        return SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)
    if model_name == "XGBoost" and HAS_XGBOOST:
        return XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported classification model: {model_name}")


def build_microbiome_pipeline(
    normalization: str,
    model_name: str,
    task_type: str,
    n_train: int,
    n_features: int,
    feature_names: list[str] | None = None,
    add_ecological_features: bool = False,
    auto_multirank: bool = False,
    higher_rank_only: bool = False,
    min_prevalence: float = 0.10,
    correlation_threshold: float | None = 0.95,
    feature_k: int | None = None,
    use_pca: bool = False,
    n_pca_components: int = 15,
    random_state: int = 42,
) -> Pipeline:
    """Create leakage-free preprocessing + estimator scikit-learn Pipeline."""
    taxa_steps: list[tuple[str, Any]] = []
    if auto_multirank and feature_names:
        taxa_steps.append(("multirank", HierarchicalTaxonomicExtractor(feature_names=feature_names)))
        prev_names = None  # resolved dynamically if multirank expands
    else:
        prev_names = feature_names

    taxa_steps.extend(
        [
            (
                "prev_filter",
                PrevalenceFilter(
                    min_prevalence=min_prevalence,
                    higher_rank_only=higher_rank_only,
                    feature_names=prev_names,
                ),
            ),
            ("normalizer", CompositionalNormalizer(method=normalization)),
            ("var_thresh", VarianceThreshold(threshold=1e-10)),
        ]
    )
    if correlation_threshold is not None and correlation_threshold < 1.0:
        taxa_steps.append(("corr_prune", CorrelationPruner(threshold=correlation_threshold)))

    if add_ecological_features and feature_names and len(feature_names) >= 3:
        feat_block: Any = FeatureUnion(
            [
                ("taxa", Pipeline(taxa_steps)),
                ("ecology", EcologicalDiversityExtractor(feature_names=feature_names)),
            ]
        )
        eff_features = n_features + len(ECOLOGICAL_FEATURE_NAMES)
    else:
        feat_block = Pipeline(taxa_steps)
        eff_features = n_features

    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("features", feat_block),
        ("scaler", StandardScaler()),
    ]
    if feature_k is not None and 1 <= int(feature_k) < max(eff_features, int(feature_k) + 1):
        score_fn = f_regression if task_type == "regression" else f_classif
        steps.append(("select_k", SafeSelectKBest(score_func=score_fn, k=int(feature_k))))
        eff_features = int(feature_k)

    if use_pca:
        n_comp = max(2, min(n_pca_components, eff_features, max(2, n_train - 2)))
        steps.append(("pca", PCA(n_components=n_comp, random_state=random_state)))
        eff_features = n_comp

    estimator = _make_estimator(model_name, task_type, eff_features, n_train=n_train, random_state=random_state)
    steps.append(("model", estimator))
    return Pipeline(steps)


def _tuning_grid(model_name: str, task_type: str, has_select_k: bool = False, n_train: int = 100) -> dict[str, list[Any]]:
    grid: dict[str, list[Any]] = {}
    large = n_train >= 180
    if task_type == "regression":
        if model_name == "Ridge":
            grid = {"model__alpha": [20.0, 80.0, 200.0, 500.0]}
        elif model_name == "ElasticNet":
            grid = {"model__alpha": [0.02, 0.06, 0.15, 0.30], "model__l1_ratio": [0.2, 0.5, 0.8]}
        elif model_name == "Lasso":
            grid = {"model__alpha": [0.02, 0.06, 0.15]}
        elif model_name == "PLSR":
            grid = {"model__n_components": [2, 3, 5, 7] if large else [1, 2, 3]}
        elif model_name in ("RandomForest", "ExtraTrees"):
            if large:
                grid = {"model__max_depth": [10, 16, None], "model__min_samples_leaf": [1, 2, 4]}
            else:
                grid = {"model__max_depth": [2, 3, 5], "model__min_samples_leaf": [4, 8, 12]}
        elif model_name == "HistGradientBoosting":
            grid = {"model__max_depth": [4, 6, 8] if large else [2, 3, 4], "model__learning_rate": [0.03, 0.06, 0.10]}
        elif model_name == "SVR":
            grid = {"model__C": [0.5, 1.5, 3.0, 6.0] if large else [0.2, 0.5, 1.2], "model__epsilon": [0.05, 0.10]}
        elif model_name == "XGBoost" and HAS_XGBOOST:
            grid = {
                "model__max_depth": [4, 6] if large else [2, 3],
                "model__learning_rate": [0.03, 0.06],
                "model__reg_lambda": [2.0, 5.0],
            }
    else:
        if model_name == "LogisticRegression":
            grid = {"model__C": [0.05, 0.2, 0.5, 1.0]}
        elif model_name in ("RandomForest", "ExtraTrees"):
            grid = {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [2, 4, 6]}
        elif model_name == "SVC":
            grid = {"model__C": [0.2, 0.5, 1.5]}
    if has_select_k and not large:
        grid["select_k__k"] = [5, 8, 15, 25]
    return grid


def _compute_feature_stability(
    pipe_template: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_obj: Any,
    cv_groups: np.ndarray | None,
    input_names: list[str],
    top_k: int = 20,
) -> pd.DataFrame:
    """Measure how often each microbial feature stays top-ranked across training CV folds."""
    fold_counts: dict[str, int] = {}
    fold_signs: dict[str, list[str]] = {}
    n_folds = 0
    for tr_i, _ in cv_obj.split(X_train, y_train, groups=cv_groups):
        n_folds += 1
        p_fold = clone(pipe_template)
        p_fold.fit(X_train[tr_i], y_train[tr_i])
        f_names = _resolve_pipeline_feature_names(p_fold, input_names)
        est = p_fold.named_steps["model"]
        signed = None
        if hasattr(est, "coef_"):
            raw_c = np.asarray(est.coef_, dtype=float).ravel()
            if len(raw_c) == len(f_names):
                scores = np.abs(raw_c)
                signed = raw_c
            else:
                scores = np.ones(len(f_names))
        elif hasattr(est, "feature_importances_"):
            scores = np.asarray(est.feature_importances_, dtype=float).ravel()
        else:
            scores = np.ones(len(f_names))
        if len(scores) != len(f_names):
            continue
        order = np.argsort(scores)[::-1][: min(top_k, len(f_names))]
        for idx in order:
            fn = f_names[int(idx)]
            fold_counts[fn] = fold_counts.get(fn, 0) + 1
            if signed is not None:
                fold_signs.setdefault(fn, []).append("+" if signed[int(idx)] >= 0 else "-")

    if not fold_counts or n_folds == 0:
        return pd.DataFrame(columns=["feature", "taxonomic_rank", "folds_selected", "total_folds", "stability_pct", "direction_signs"])
    rows = [
        {
            "feature": k,
            "taxonomic_rank": infer_feature_taxonomic_rank(k),
            "folds_selected": v,
            "total_folds": n_folds,
            "stability_pct": round(100.0 * v / n_folds, 1),
            "direction_signs": "".join(fold_signs.get(k, [])),
        }
        for k, v in fold_counts.items()
    ]
    return pd.DataFrame(rows).sort_values(["folds_selected", "feature"], ascending=[False, True]).head(20).reset_index(drop=True)


def train_and_evaluate_microbiome(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    group_col: str | None = None,
    task_type: str | None = None,
    normalization: str = "log1p",
    add_ecological_features: bool = False,
    auto_multirank: bool = False,
    higher_rank_only: bool = False,
    min_prevalence: float = 0.15,
    correlation_threshold: float | None = 0.92,
    feature_k: int | None = None,
    use_pca: bool = False,
    n_pca_components: int = 10,
    model_name: str = "ExtraTrees",
    validation_strategy: str = "auto",
    tune_hyperparams: bool = False,
    compute_interpretability: bool = True,
    test_size: float = 0.20,
    cv_folds: int = 5,
    random_state: int = 42,
) -> MicrobiomeTrainResult:
    """Fit and honestly evaluate a microbiome pipeline under stratified, grouped, or LOSO validation."""
    t0 = time.perf_counter()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    clean_df = df.dropna(subset=[target_col]).copy()
    if feature_cols is None or len(feature_cols) == 0:
        feature_cols = infer_microbiome_features(clean_df, target_col, group_col)
    if len(feature_cols) == 0:
        raise ValueError("No numeric predictor features found for microbiome modeling.")
    if len(clean_df) < 12:
        raise ValueError(f"At least 12 complete samples required; got {len(clean_df)}.")

    detected_task = task_type or detect_target_type(clean_df[target_col])
    X = clean_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_raw = clean_df[target_col]

    warnings: list[str] = []
    if len(feature_cols) > len(clean_df):
        warnings.append(
            f"High-dimensional regime (p={len(feature_cols)} > n={len(clean_df)}); "
            "train-only prevalence filtering and regularization active."
        )

    label_encoder: LabelEncoder | None = None
    if detected_task == "classification":
        label_encoder = LabelEncoder()
        y_arr = label_encoder.fit_transform(y_raw.astype(str))
        class_labels = [str(c) for c in label_encoder.classes_]
    else:
        y_arr = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(y_arr)
        X = X.loc[valid_mask]
        clean_df = clean_df.loc[valid_mask]
        y_arr = y_arr[valid_mask]
        class_labels = []

    X_np = X.to_numpy(dtype=float)
    groups = clean_df[group_col].astype(str).to_numpy() if group_col and group_col in clean_df.columns else None

    # ── Leave-One-Study-Out (LOSO) full cross-study evaluation mode ───────────
    if validation_strategy == "loso" and groups is not None and len(np.unique(groups)) >= 3:
        unique_g = np.unique(groups)
        n_splits = len(unique_g)
        cv_obj: Any = GroupKFold(n_splits=n_splits)
        pipe = build_microbiome_pipeline(
            normalization=normalization,
            model_name=model_name,
            task_type=detected_task,
            n_train=int(len(X_np) * (n_splits - 1) / n_splits),
            n_features=len(feature_cols),
            feature_names=feature_cols,
            add_ecological_features=add_ecological_features,
            auto_multirank=auto_multirank,
            higher_rank_only=higher_rank_only,
            min_prevalence=min_prevalence,
            correlation_threshold=correlation_threshold,
            feature_k=feature_k,
            use_pca=use_pca,
            n_pca_components=n_pca_components,
            random_state=random_state,
        )
        tuned_params: dict[str, Any] = {}
        if tune_hyperparams:
            grid = _tuning_grid(model_name, detected_task, has_select_k=("select_k" in pipe.named_steps), n_train=len(X_np))
            if grid:
                sc_metric = "neg_root_mean_squared_error" if detected_task == "regression" else "balanced_accuracy"
                search = RandomizedSearchCV(
                    pipe,
                    param_distributions=grid,
                    n_iter=min(5, int(np.prod([len(v) for v in grid.values()]))),
                    cv=cv_obj,
                    scoring=sc_metric,
                    random_state=random_state,
                    n_jobs=-1,
                )
                search.fit(X_np, y_arr, groups=groups)
                pipe = search.best_estimator_
                tuned_params = dict(search.best_params_)

        loso_preds = np.asarray(cross_val_predict(pipe, X_np, y_arr, groups=groups, cv=cv_obj, n_jobs=-1)).ravel()
        dummy_loso = np.asarray(
            cross_val_predict(DummyRegressor(strategy="mean"), X_np, y_arr, groups=groups, cv=cv_obj, n_jobs=-1)
        ).ravel()

        fold_scores: list[float] = []
        for _, te_i in cv_obj.split(X_np, y_arr, groups=groups):
            if len(te_i) >= 2 and np.std(y_arr[te_i]) > 1e-9:
                fold_scores.append(round(float(r2_score(y_arr[te_i], loso_preds[te_i])), 4))

        pipe.fit(X_np, y_arr)
        tr_preds = np.asarray(pipe.predict(X_np)).ravel()

        X_trans = X_np.copy()
        for _, step in list(pipe.named_steps.items())[:-1]:
            X_trans = step.transform(X_trans)
        n_used = int(X_trans.shape[1])
        selected_taxa = _resolve_pipeline_feature_names(pipe, feature_cols)
        excluded_cols = [c for c in df.columns if c not in feature_cols and c != target_col]

        centroid = np.mean(X_trans, axis=0)
        dists = np.linalg.norm(X_trans - centroid, axis=1)
        ood_thr = float(np.percentile(dists, 95))

        train_metrics = compute_regression_metrics(y_arr, tr_preds, n_features=n_used)
        loso_metrics = compute_regression_metrics(y_arr, loso_preds, n_features=n_used)
        base_metrics = compute_regression_metrics(y_arr, dummy_loso, n_features=1)

        pred_df = pd.DataFrame(
            {
                "sample_index": clean_df.index,
                "study_id": groups,
                "y_true": y_arr,
                "y_pred": loso_preds,
                "residual": loso_preds - y_arr,
                "ood_distance": np.round(dists, 3),
                "ood_flag": dists > ood_thr,
            }
        )
        err_rows = []
        for st_id, grp in pred_df.groupby("study_id"):
            st_m = compute_regression_metrics(grp["y_true"], grp["y_pred"])
            err_rows.append(
                {
                    "study_id": st_id,
                    "n_samples": len(grp),
                    "obs_mean": round(float(grp["y_true"].mean()), 3),
                    "pred_mean": round(float(grp["y_pred"].mean()), 3),
                    "r2": st_m["r2"],
                    "rmse": st_m["rmse"],
                    "mae": st_m["mae"],
                    "bias": st_m["bias"],
                }
            )
        error_by_study_df = pd.DataFrame(err_rows)

        rel_status = assess_model_reliability(
            task_type="regression",
            cv_metrics=loso_metrics,
            test_metrics=loso_metrics,
            baseline_metrics=base_metrics,
            n_train=int(len(X_np) * (n_splits - 1) / n_splits),
            n_test=len(X_np),
            is_leakage_free=True,
        )
        if compute_interpretability:
            imp_df = compute_feature_importance_df(pipe, X_np, y_arr, feature_names=feature_cols, scoring="r2", random_state=random_state)
            shap_df = compute_shap_summary_df(pipe, X_np, feature_names=feature_cols, top_n=20)
            stability_df = _compute_feature_stability(pipe, X_np, y_arr, cv_obj, groups, feature_cols, top_k=20)
        else:
            imp_df = pd.DataFrame(columns=["feature", "importance", "std"])
            shap_df = None
            stability_df = pd.DataFrame()
        b_rmse = base_metrics.get("rmse")
        m_rmse = loso_metrics.get("rmse")
        imp_pct = round(100.0 * (float(b_rmse) - float(m_rmse)) / float(b_rmse), 2) if (b_rmse and m_rmse is not None) else None

        sel_parts = [f"Prevalence>={min_prevalence:.2f}", f"Norm={normalization}"]
        if higher_rank_only:
            sel_parts.append("UniversalHigherRank")
        if "select_k" in pipe.named_steps:
            sel_parts.append(f"SelectKBest(k={tuned_params.get('select_k__k', feature_k)})")

        return MicrobiomeTrainResult(
            task_type="regression",
            model_name=model_name,
            target_col=target_col,
            normalization=normalization,
            validation_method=f"{n_splits}-Study Leave-One-Study-Out (LOSO GroupKFold)",
            n_train=int(len(X_np) * (n_splits - 1) / n_splits),
            n_test=len(X_np),
            n_groups_train=n_splits - 1,
            n_groups_test=n_splits,
            n_features_raw=len(feature_cols),
            n_features_used=n_used,
            train_metrics=train_metrics,
            cv_metrics=loso_metrics,
            test_metrics=loso_metrics,
            baseline_metrics=base_metrics,
            train_time_sec=round(time.perf_counter() - t0, 3),
            reliability_status=rel_status,
            predictions_df=pred_df.reset_index(drop=True),
            feature_importance_df=imp_df,
            shap_df=shap_df,
            selected_taxa=selected_taxa,
            excluded_cols=excluded_cols,
            selection_method=" -> ".join(sel_parts),
            feature_stability_df=stability_df,
            error_by_study_df=error_by_study_df,
            ood_summary={
                "threshold_95": round(ood_thr, 3),
                "test_dist_median": round(float(np.median(dists)), 3),
                "test_dist_max": round(float(np.max(dists)), 3),
                "n_ood_test": int(np.sum(dists > ood_thr)),
            },
            cv_fold_scores=fold_scores,
            rmse_improvement_pct=imp_pct,
            warnings=warnings,
            pipeline=pipe,
            hyperparameters={"tuned": tuned_params, "min_prevalence": min_prevalence, "higher_rank_only": higher_rank_only},
        )

    # ── Train / Untouched Test split (Stratified Reference vs Grouped Unseen Study) ──
    use_group_split = (
        validation_strategy in ("auto", "group_holdout")
        and groups is not None
        and len(np.unique(groups)) >= 3
    )
    if validation_strategy == "stratified_holdout" and groups is not None:
        _, g_counts = np.unique(groups, return_counts=True)
        if np.all(g_counts >= 2):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_idx, test_idx = next(sss.split(X_np, groups))
        else:
            train_idx, test_idx = train_test_split(np.arange(len(y_arr)), test_size=test_size, random_state=random_state)
        val_method = f"Study-Stratified Untouched Holdout + {cv_folds}-Fold CV"
    elif use_group_split:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X_np, y_arr, groups))
        val_method = f"GroupShuffleSplit + GroupKFold ({group_col})"
    elif detected_task == "classification":
        counts_per_class = np.bincount(y_arr)
        can_stratify = np.all(counts_per_class >= 2)
        strat = y_arr if can_stratify else None
        idx_all = np.arange(len(y_arr))
        train_idx, test_idx = train_test_split(
            idx_all, test_size=test_size, stratify=strat, random_state=random_state
        )
        val_method = "Stratified Holdout + StratifiedKFold" if can_stratify else "Random Holdout + KFold"
        if group_col is None:
            warnings.append("No batch/study group column selected — using within-dataset split.")
    else:
        idx_all = np.arange(len(y_arr))
        train_idx, test_idx = train_test_split(idx_all, test_size=test_size, random_state=random_state)
        val_method = f"Untouched Holdout + {cv_folds}-Fold CV"
        if group_col is None:
            warnings.append("No batch/study group column selected — using random holdout split.")

    X_train, X_test = X_np[train_idx], X_np[test_idx]
    y_train, y_test = y_arr[train_idx], y_arr[test_idx]
    g_train = groups[train_idx] if groups is not None else None

    shift_detected = False
    if len(test_idx) < 10:
        warnings.append(
            f"Small untouched test set (n_test={len(test_idx)}): single outlier or study shift can swing R² strongly."
        )
    if use_group_split and g_train is not None and len(np.unique(g_train)) < 3:
        warnings.append(
            f"Only {len(np.unique(g_train))} study/group(s) inside training split — cross-study generalization cannot be learned reliably."
        )
    if detected_task == "regression" and (
        float(np.min(y_test)) < float(np.min(y_train)) - 0.15
        or float(np.max(y_test)) > float(np.max(y_train)) + 0.15
    ):
        shift_detected = True
        warnings.append(
            f"Distribution shift detected: Test target range [{np.min(y_test):.2f}, {np.max(y_test):.2f}] extends outside training range [{np.min(y_train):.2f}, {np.max(y_train):.2f}]."
        )

    pipe = build_microbiome_pipeline(
        normalization=normalization,
        model_name=model_name,
        task_type=detected_task,
        n_train=len(X_train),
        n_features=len(feature_cols),
        feature_names=feature_cols,
        add_ecological_features=add_ecological_features,
        auto_multirank=auto_multirank,
        higher_rank_only=higher_rank_only,
        min_prevalence=min_prevalence,
        correlation_threshold=correlation_threshold,
        feature_k=feature_k,
        use_pca=use_pca,
        n_pca_components=n_pca_components,
        random_state=random_state,
    )

    # CV strategy strictly inside training split
    if use_group_split and g_train is not None and len(np.unique(g_train)) >= 2:
        n_splits = min(cv_folds, len(np.unique(g_train)))
        cv_obj = GroupKFold(n_splits=n_splits)
        cv_groups = g_train
    elif detected_task == "classification":
        min_cls = int(np.min(np.bincount(y_train)))
        n_splits = max(2, min(cv_folds, min_cls))
        cv_obj = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            if min_cls >= 2
            else KFold(n_splits=min(cv_folds, len(X_train)), shuffle=True, random_state=random_state)
        )
        cv_groups = None
    else:
        n_splits = max(2, min(cv_folds, len(X_train) // 3))
        cv_obj = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_groups = None

    tuned_params = {}
    if tune_hyperparams:
        grid = _tuning_grid(model_name, detected_task, has_select_k=("select_k" in pipe.named_steps), n_train=len(X_train))
        if grid:
            sc_metric = "neg_root_mean_squared_error" if detected_task == "regression" else "balanced_accuracy"
            search = RandomizedSearchCV(
                pipe,
                param_distributions=grid,
                n_iter=min(5, int(np.prod([len(v) for v in grid.values()]))),
                cv=cv_obj,
                scoring=sc_metric,
                random_state=random_state,
                n_jobs=-1,
            )
            search.fit(X_train, y_train, groups=cv_groups)
            pipe = search.best_estimator_
            tuned_params = dict(search.best_params_)

    cv_preds = cross_val_predict(pipe, X_train, y_train, groups=cv_groups, cv=cv_obj, n_jobs=-1)
    cv_preds_arr = np.asarray(cv_preds).ravel()

    cv_fold_scores: list[float] = []
    if detected_task == "regression":
        for _, val_i in cv_obj.split(X_train, y_train, groups=cv_groups):
            if len(val_i) >= 2 and np.std(y_train[val_i]) > 1e-9:
                cv_fold_scores.append(round(float(r2_score(y_train[val_i], cv_preds_arr[val_i])), 4))

    pipe.fit(X_train, y_train)
    train_pred = np.asarray(pipe.predict(X_train)).ravel()
    test_pred = np.asarray(pipe.predict(X_test)).ravel()

    if detected_task == "regression":
        dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
        base_pred = dummy.predict(X_test)
    else:
        dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        base_pred = dummy.predict(X_test)

    test_proba = None
    if detected_task == "classification" and hasattr(pipe, "predict_proba"):
        try:
            test_proba = pipe.predict_proba(X_test)
        except Exception:
            test_proba = None

    X_train_trans = X_train.copy()
    X_test_trans = X_test.copy()
    for _, step in list(pipe.named_steps.items())[:-1]:
        X_train_trans = step.transform(X_train_trans)
        X_test_trans = step.transform(X_test_trans)
    n_used = int(X_test_trans.shape[1])

    selected_taxa = _resolve_pipeline_feature_names(pipe, feature_cols)
    excluded_cols = [c for c in df.columns if c not in feature_cols and c != target_col]

    centroid = np.mean(X_train_trans, axis=0)
    tr_dists = np.linalg.norm(X_train_trans - centroid, axis=1)
    te_dists = np.linalg.norm(X_test_trans - centroid, axis=1)
    ood_thr = float(np.percentile(tr_dists, 95)) if len(tr_dists) >= 5 else float(np.max(tr_dists) + 1.0)
    n_ood = int(np.sum(te_dists > ood_thr))
    if n_ood > 0:
        warnings.append(
            f"OOD Microbial Drift: {n_ood}/{len(te_dists)} test sample(s) exceed 95th percentile training distance ({ood_thr:.2f})."
        )
    ood_summary = {
        "threshold_95": round(ood_thr, 3),
        "test_dist_median": round(float(np.median(te_dists)), 3) if len(te_dists) else 0.0,
        "test_dist_max": round(float(np.max(te_dists)), 3) if len(te_dists) else 0.0,
        "n_ood_test": n_ood,
    }

    pca_var = None
    if "pca" in pipe.named_steps:
        pca_var = float(np.sum(pipe.named_steps["pca"].explained_variance_ratio_))

    n_groups_tr = int(len(np.unique(g_train))) if g_train is not None else 0
    n_groups_te = int(len(np.unique(groups[test_idx]))) if groups is not None else 0

    imp_pct: float | None = None
    if detected_task == "regression":
        train_metrics = compute_regression_metrics(y_train, train_pred, n_features=n_used)
        cv_metrics = compute_regression_metrics(y_train, cv_preds_arr, n_features=n_used)
        test_metrics = compute_regression_metrics(y_test, test_pred, n_features=n_used)
        baseline_metrics = compute_regression_metrics(y_test, base_pred, n_features=1)
        b_rmse = baseline_metrics.get("rmse")
        m_rmse = test_metrics.get("rmse")
        if b_rmse and m_rmse is not None and float(b_rmse) > 1e-12:
            imp_pct = round(100.0 * (float(b_rmse) - float(m_rmse)) / float(b_rmse), 2)
        scoring = "r2"
        pred_df = pd.DataFrame(
            {
                "sample_index": clean_df.index[test_idx],
                "y_true": y_test,
                "y_pred": test_pred,
                "residual": test_pred - y_test,
                "ood_distance": np.round(te_dists, 3),
                "ood_flag": te_dists > ood_thr,
            }
        )
        if groups is not None:
            pred_df["study_id"] = groups[test_idx]
            err_rows = []
            for st_id, grp in pred_df.groupby("study_id"):
                st_m = compute_regression_metrics(grp["y_true"], grp["y_pred"])
                err_rows.append(
                    {
                        "study_id": st_id,
                        "n_samples": len(grp),
                        "obs_mean": round(float(grp["y_true"].mean()), 3),
                        "pred_mean": round(float(grp["y_pred"].mean()), 3),
                        "r2": st_m["r2"],
                        "rmse": st_m["rmse"],
                        "mae": st_m["mae"],
                        "bias": st_m["bias"],
                    }
                )
            error_by_study_df = pd.DataFrame(err_rows)
        else:
            error_by_study_df = pd.DataFrame()
    else:
        assert label_encoder is not None
        y_train_lbl = label_encoder.inverse_transform(y_train)
        tr_lbl = label_encoder.inverse_transform(train_pred.astype(int))
        cv_lbl = label_encoder.inverse_transform(cv_preds_arr.astype(int))
        y_test_lbl = label_encoder.inverse_transform(y_test)
        test_lbl = label_encoder.inverse_transform(test_pred.astype(int))
        base_lbl = label_encoder.inverse_transform(base_pred.astype(int))

        train_metrics = compute_classification_metrics(y_train_lbl, tr_lbl, labels=class_labels)
        cv_metrics = compute_classification_metrics(y_train_lbl, cv_lbl, labels=class_labels)
        test_metrics = compute_classification_metrics(
            y_test_lbl, test_lbl, y_proba=test_proba, labels=class_labels
        )
        baseline_metrics = compute_classification_metrics(y_test_lbl, base_lbl, labels=class_labels)
        scoring = "balanced_accuracy"
        pred_df = pd.DataFrame(
            {
                "sample_index": clean_df.index[test_idx],
                "y_true": y_test_lbl,
                "y_pred": test_lbl,
                "correct": (y_test_lbl == test_lbl),
                "ood_distance": np.round(te_dists, 3),
                "ood_flag": te_dists > ood_thr,
            }
        )
        if groups is not None:
            pred_df["study_id"] = groups[test_idx]
        if test_proba is not None and test_proba.ndim == 2:
            pred_df["confidence"] = np.max(test_proba, axis=1).round(4)
        error_by_study_df = pd.DataFrame()

    rel_status = assess_model_reliability(
        task_type=detected_task,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        baseline_metrics=baseline_metrics,
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        is_leakage_free=True,
        distribution_shift_flag=shift_detected,
    )
    if groups is not None and n_groups_tr < 3 and rel_status == "Validated within tested domain":
        rel_status = "Insufficient independent studies"

    if compute_interpretability:
        imp_df = compute_feature_importance_df(
            pipe, X_test, y_test, feature_names=feature_cols, scoring=scoring, random_state=random_state
        )
        shap_df = compute_shap_summary_df(pipe, X_test, feature_names=feature_cols, top_n=20)
        stability_df = _compute_feature_stability(pipe, X_train, y_train, cv_obj, cv_groups, feature_cols, top_k=20)
    else:
        imp_df = pd.DataFrame(columns=["feature", "importance", "std"])
        shap_df = None
        stability_df = pd.DataFrame()
    elapsed = round(time.perf_counter() - t0, 3)

    sel_method_parts = [f"Prevalence>={min_prevalence:.2f}", f"Norm={normalization}"]
    if auto_multirank:
        sel_method_parts.insert(0, "SILVA_MultiRank+LogRatios")
    if higher_rank_only:
        sel_method_parts.append("UniversalHigherRank")
    if correlation_threshold is not None and correlation_threshold < 1.0:
        sel_method_parts.append(f"Corr<{correlation_threshold:.2f}")
    if "select_k" in pipe.named_steps:
        sel_method_parts.append(f"SelectKBest(k={tuned_params.get('select_k__k', feature_k)})")
    if use_pca:
        sel_method_parts.append(f"PCA({n_pca_components})")

    return MicrobiomeTrainResult(
        task_type=detected_task,
        model_name=model_name,
        target_col=target_col,
        normalization=normalization,
        validation_method=val_method,
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        n_groups_train=n_groups_tr,
        n_groups_test=n_groups_te,
        n_features_raw=len(feature_cols),
        n_features_used=n_used,
        train_metrics=train_metrics,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        baseline_metrics=baseline_metrics,
        train_time_sec=elapsed,
        reliability_status=rel_status,
        predictions_df=pred_df.reset_index(drop=True),
        feature_importance_df=imp_df,
        shap_df=shap_df,
        selected_taxa=selected_taxa,
        excluded_cols=excluded_cols,
        selection_method=" -> ".join(sel_method_parts),
        feature_stability_df=stability_df,
        error_by_study_df=error_by_study_df,
        ood_summary=ood_summary,
        cv_fold_scores=cv_fold_scores,
        rmse_improvement_pct=imp_pct,
        pca_explained_variance=round(pca_var, 4) if pca_var is not None else None,
        warnings=warnings,
        pipeline=pipe,
        hyperparameters={
            "normalization": normalization,
            "add_ecological_features": add_ecological_features,
            "auto_multirank": auto_multirank,
            "higher_rank_only": higher_rank_only,
            "min_prevalence": min_prevalence,
            "correlation_threshold": correlation_threshold,
            "use_pca": use_pca,
            "n_pca_components": n_pca_components if use_pca else None,
            "feature_k": tuned_params.get("select_k__k", feature_k),
            "validation_strategy": validation_strategy,
            "tuned": tuned_params,
        },
    )
