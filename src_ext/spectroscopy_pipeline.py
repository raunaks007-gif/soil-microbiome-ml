"""Configurable Vis-NIR & MIR Soil Spectroscopy ML Pipeline.

Implements leak-free scikit-learn preprocessing (absorbance, Savitzky-Golay
smoothing, SNV, fit-on-train MSC, 1st/2nd derivative, linear detrending,
and scaling) plus PLSR, Ridge, ElasticNet, SVR, RandomForest, ExtraTrees,
GradientBoosting, and XGBoost with uncertainty intervals and wavelength importance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import detrend as scipy_detrend
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src_ext.model_evaluation import compute_regression_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OSSL_DIR = PROJECT_ROOT / "data_ext" / "ossl_icraf"

SPECTROSCOPY_MODELS = [
    "Spectral Ensemble (SVR+Ridge+XGB+MBL)",
    "SVR",
    "Ridge",
    "PLSR",
    "Local_MBL (Spectral Neighbors)",
] + (["PLS + XGBoost", "XGBoost"] if HAS_XGBOOST else []) + [
    "ElasticNet",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
]

_WL_PATTERNS = [
    re.compile(r"^scan_(?:visnir|mir)\.(\d+(?:\.\d+)?)_"),
    re.compile(r"^(?:wl|nm|band|wave|cm1|wavenumber)[_.]?(\d+(?:\.\d+)?)$", re.IGNORECASE),
    re.compile(r"^(\d{3,4}(?:\.\d+)?)$"),
]


def detect_spectral_columns(df: pd.DataFrame) -> tuple[list[str], list[float]]:
    """Automatically identify spectral wavelength columns and numeric wavelengths."""
    found: list[tuple[float, str]] = []
    for col in df.columns:
        s = str(col).strip()
        for pat in _WL_PATTERNS:
            m = pat.match(s)
            if m and pd.api.types.is_numeric_dtype(df[col]):
                found.append((float(m.group(1)), s))
                break
    found.sort(key=lambda x: x[0])
    return [c for _, c in found], [wl for wl, _ in found]


def infer_spectral_targets(df: pd.DataFrame, spectral_cols: list[str]) -> list[str]:
    """Identify candidate numeric target columns excluding wavelengths and coordinates."""
    spec_set = set(spectral_cols)
    exclude = {
        "id",
        "sample_id",
        "id.layer_local_c",
        "id.layer_uuid_txt",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "latitude.point_wgs84_dd",
        "longitude.point_wgs84_dd",
        "layer.sequence_usda_uint16",
    }
    cands = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in spec_set and str(col).lower() not in exclude:
            cands.append(str(col))
    return cands


def safe_expm1(z: Any) -> Any:
    """Invert log1p predictions safely without overflow on extreme extrapolations."""
    return np.expm1(np.clip(z, -20.0, 20.0))


class StrideSliceTransformer(TransformerMixin, BaseEstimator):
    """Deterministic spectral edge-trimming & band-striding transformer."""

    def __init__(self, trim_left: int = 0, trim_right: int = 0, stride: int = 1) -> None:
        self.trim_left = trim_left
        self.trim_right = trim_right
        self.stride = stride

    def fit(self, X: Any, y: Any = None) -> "StrideSliceTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        n_cols = arr.shape[1]
        left = max(0, int(self.trim_left))
        right = n_cols - max(0, int(self.trim_right))
        if right <= left + 4:
            left, right = 0, n_cols
        step = max(1, int(self.stride))
        return arr[:, left:right:step]


class PLSTransformer(TransformerMixin, BaseEstimator):
    """2D-output PLS supervised projection safe inside scikit-learn Pipelines."""

    def __init__(self, n_components: int = 35) -> None:
        self.n_components = n_components

    def fit(self, X: Any, y: Any) -> "PLSTransformer":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        k = max(2, min(int(self.n_components), max(2, X_arr.shape[0] - 2), X_arr.shape[1]))
        self.pls_ = PLSRegression(n_components=k)
        self.pls_.fit(X_arr, y_arr)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(self.pls_.transform(np.asarray(X, dtype=float)), dtype=float)


class SpectralPreprocessor(TransformerMixin, BaseEstimator):
    """Configurable spectral pretreatment pipeline with leak-free fit-on-train MSC."""

    def __init__(
        self,
        convert_to_absorbance: bool = False,
        savgol_smooth: bool = True,
        savgol_window: int = 11,
        savgol_poly: int = 2,
        snv: bool = True,
        msc: bool = False,
        derivative: int | str = 0,
        detrend: bool = False,
        trim_edges: int = 0,
    ) -> None:
        self.convert_to_absorbance = convert_to_absorbance
        self.savgol_smooth = savgol_smooth
        self.savgol_window = savgol_window
        self.savgol_poly = savgol_poly
        self.snv = snv
        self.msc = msc
        self.derivative = derivative
        self.detrend = detrend
        self.trim_edges = trim_edges
        self.msc_reference_: np.ndarray | None = None

    def _safe_window(self, n_bands: int) -> int:
        win = max(5, min(int(self.savgol_window), n_bands if n_bands % 2 == 1 else n_bands - 1))
        if win % 2 == 0:
            win = max(5, win - 1)
        return win

    @staticmethod
    def _row_snv(arr: np.ndarray) -> np.ndarray:
        mu = np.mean(arr, axis=1, keepdims=True)
        sd = np.std(arr, axis=1, keepdims=True)
        return (arr - mu) / np.where(sd < 1e-10, 1.0, sd)

    def _apply_pre_msc(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        trim = int(self.trim_edges)
        if trim > 0 and arr.shape[1] > 2 * trim + 10:
            arr = arr[:, trim:-trim]
        if self.convert_to_absorbance:
            arr = -np.log10(np.clip(arr, 1e-4, None))
        n_bands = arr.shape[1]
        win = self._safe_window(n_bands)
        poly = min(int(self.savgol_poly), win - 1)
        if self.savgol_smooth and n_bands >= 5:
            arr = savgol_filter(arr, window_length=win, polyorder=poly, deriv=0, axis=1)
        if self.detrend and n_bands >= 3:
            arr = scipy_detrend(arr, axis=1, type="linear")
        return arr

    def fit(self, X: Any, y: Any = None) -> "SpectralPreprocessor":
        arr = self._apply_pre_msc(np.asarray(X, dtype=float))
        if self.msc:
            self.msc_reference_ = np.mean(arr, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = self._apply_pre_msc(np.asarray(X, dtype=float))
        if self.msc and self.msc_reference_ is not None:
            ref = self.msc_reference_
            out = np.empty_like(arr)
            for i in range(arr.shape[0]):
                slope, intercept = np.polyfit(ref, arr[i], 1)
                safe_slope = slope if abs(slope) > 1e-8 else 1.0
                out[i] = (arr[i] - intercept) / safe_slope
            arr = out

        base = self._row_snv(arr) if self.snv else arr

        if self.derivative == "multi" and arr.shape[1] >= 7:
            win = self._safe_window(arr.shape[1])
            poly1 = max(1, min(int(self.savgol_poly), win - 1))
            poly2 = max(2, min(int(self.savgol_poly), win - 1))
            sg1 = self._row_snv(savgol_filter(arr, window_length=win, polyorder=poly1, deriv=1, axis=1))
            sg2 = self._row_snv(savgol_filter(arr, window_length=win, polyorder=poly2, deriv=2, axis=1))
            return np.hstack([base, sg1, sg2])

        if self.derivative in (1, 2) and arr.shape[1] >= 7:
            win = self._safe_window(arr.shape[1])
            poly = max(int(self.derivative), min(int(self.savgol_poly), win - 1))
            deriv_arr = savgol_filter(base, window_length=win, polyorder=poly, deriv=int(self.derivative), axis=1)
            return self._row_snv(deriv_arr) if self.snv else deriv_arr
        return base


class LocalSpectralMBLRegressor(RegressorMixin, BaseEstimator):
    """Memory-Based Learning (MBL): fits local weighted Ridge per sample on nearest spectra.

    Reduces regional domain-shift bias by matching each test sample to its k closest
    training soil spectra in regularized PCA space (Ramirez-Lopez et al., 2013).
    """

    def __init__(
        self,
        k_neighbors: int = 120,
        n_pca: int = 40,
        ridge_alpha: float = 15.0,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.n_pca = n_pca
        self.ridge_alpha = ridge_alpha

    def fit(self, X: Any, y: Any) -> "LocalSpectralMBLRegressor":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        n_comp = max(2, min(int(self.n_pca), X_arr.shape[1], max(2, X_arr.shape[0] - 2)))
        solver = "randomized" if X_arr.shape[1] > 100 and X_arr.shape[0] > 100 else "auto"
        self.pca_ = PCA(n_components=n_comp, svd_solver=solver, random_state=42)
        self.Z_train_ = self.pca_.fit_transform(X_arr)
        self.y_train_ = y_arr
        n_train = len(self.y_train_)
        self.k_eff_ = max(min(12, n_train), min(int(self.k_neighbors), max(min(12, n_train), int(0.45 * n_train)), n_train))
        self.nn_ = NearestNeighbors(n_neighbors=self.k_eff_, metric="euclidean").fit(self.Z_train_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        Z_test = self.pca_.transform(X_arr)
        dists, indices = self.nn_.kneighbors(Z_test, return_distance=True)
        preds = np.empty(len(Z_test), dtype=float)
        local_reg = Ridge(alpha=float(self.ridge_alpha))
        for i in range(len(Z_test)):
            nn_idx = indices[i]
            nn_d = dists[i]
            scale = float(np.max(nn_d)) * 1.05 + 1e-8
            u = np.clip(nn_d / scale, 0.0, 0.999)
            w = (1.0 - u ** 3) ** 3  # tricube similarity kernel
            if np.sum(w) <= 1e-8:
                w = np.ones_like(nn_d)
            local_reg.fit(self.Z_train_[nn_idx], self.y_train_[nn_idx], sample_weight=w)
            preds[i] = float(local_reg.predict(Z_test[i : i + 1])[0])
        return preds


@dataclass
class SpectroscopyTrainResult:
    model_name: str
    target_col: str
    validation_method: str
    preprocessing_summary: str
    n_train: int
    n_test: int
    n_wavelengths: int
    wavelengths: list[float]
    spectral_cols: list[str]
    X_raw_sample: np.ndarray
    X_preprocessed_sample: np.ndarray
    cv_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    predictions_df: pd.DataFrame
    wavelength_importance_df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    pipeline: Any = None


def _make_spectral_estimator(
    model_name: str,
    n_train: int,
    n_wavelengths: int,
    n_pls_components: int = 24,
    random_state: int = 42,
) -> Any:
    if model_name == "Spectral Ensemble (SVR+Ridge+XGB+MBL)":
        ests: list[tuple[str, Any]] = [
            ("ridge", Ridge(alpha=200.0)),
            ("svr", SVR(C=40.0, epsilon=0.05, kernel="rbf")),
            ("mbl", LocalSpectralMBLRegressor(k_neighbors=120, n_pca=min(40, n_wavelengths), ridge_alpha=15.0)),
        ]
        weights = [0.30, 0.50, 0.20]
        if HAS_XGBOOST and n_train >= 40:
            ests.insert(
                1,
                (
                    "pls_xgb",
                    Pipeline(
                        [
                            ("pls", PLSTransformer(n_components=min(35, n_wavelengths))),
                            (
                                "xgb",
                                XGBRegressor(
                                    n_estimators=240,
                                    max_depth=4,
                                    learning_rate=0.05,
                                    subsample=0.8,
                                    colsample_bytree=0.8,
                                    reg_lambda=5.0,
                                    random_state=random_state,
                                    n_jobs=1,
                                ),
                            ),
                        ]
                    ),
                ),
            )
            weights = [0.25, 0.25, 0.35, 0.15]
        return VotingRegressor(estimators=ests, weights=weights)
    if model_name == "PLS + XGBoost" and HAS_XGBOOST:
        return Pipeline(
            [
                ("pls", PLSTransformer(n_components=min(35, n_wavelengths))),
                (
                    "xgb",
                    XGBRegressor(
                        n_estimators=240,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    if model_name == "PLSR":
        n_comp = max(2, min(int(n_pls_components), n_wavelengths, max(2, n_train - 5)))
        return PLSRegression(n_components=n_comp)
    if model_name == "Local_MBL (Spectral Neighbors)":
        return LocalSpectralMBLRegressor(k_neighbors=120, n_pca=min(40, n_wavelengths), ridge_alpha=15.0)
    if model_name == "Ridge":
        return Ridge(alpha=200.0)
    if model_name == "ElasticNet":
        return ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=4000, random_state=random_state)
    if model_name == "SVR":
        return SVR(C=40.0, epsilon=0.05, kernel="rbf")
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=180, max_depth=14, min_samples_leaf=3, random_state=random_state, n_jobs=1
        )
    if model_name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=180, max_depth=16, min_samples_leaf=3, random_state=random_state, n_jobs=1
        )
    if model_name == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=random_state
        )
    if model_name == "XGBoost" and HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported spectroscopy model: {model_name}")


def _fold_multi_block(arr: np.ndarray, n_bands: int) -> np.ndarray:
    """Fold multi-derivative concatenated vector back onto original wavelength axis."""
    if len(arr) == n_bands:
        return arr
    if n_bands > 0 and len(arr) % n_bands == 0:
        return arr.reshape(-1, n_bands).sum(axis=0)
    return arr


def _compute_wavelength_importance(
    pipeline: Pipeline,
    spectral_cols: list[str],
    wavelengths: list[float],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Extract coefficient/feature importance across wavelengths cleanly."""
    model = pipeline.named_steps["model"]
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_

    n_bands = len(spectral_cols)
    imp: np.ndarray | None = None
    if hasattr(model, "coef_"):
        c = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        if len(c) in (n_bands, 3 * n_bands):
            imp = _fold_multi_block(c, n_bands)
    elif hasattr(model, "feature_importances_"):
        fi = np.asarray(model.feature_importances_, dtype=float).ravel()
        if len(fi) in (n_bands, 3 * n_bands):
            imp = _fold_multi_block(fi, n_bands)

    if imp is None:
        # Fallback: absolute correlation between preprocessed test spectra & predicted values
        X_pre = X_test.copy()
        for _, step in list(pipeline.named_steps.items())[:-1]:
            X_pre = step.transform(X_pre)
        yp = np.asarray(pipeline.predict(X_test), dtype=float).ravel()
        corrs = np.zeros(X_pre.shape[1])
        for j in range(X_pre.shape[1]):
            col = X_pre[:, j]
            if np.std(col) > 1e-12 and np.std(yp) > 1e-12:
                corrs[j] = abs(float(np.corrcoef(col, yp)[0, 1]))
        corrs = np.nan_to_num(corrs, nan=0.0)
        if len(corrs) in (n_bands, 3 * n_bands):
            imp = _fold_multi_block(corrs, n_bands)
        else:
            imp = np.interp(np.linspace(0, 1, n_bands), np.linspace(0, 1, len(corrs)), corrs) if len(corrs) > 0 else np.zeros(n_bands)

    return pd.DataFrame(
        {
            "band": spectral_cols,
            "wavelength": wavelengths if len(wavelengths) == len(spectral_cols) else np.arange(len(spectral_cols)),
            "importance": imp,
        }
    )


def train_and_evaluate_spectroscopy(
    df: pd.DataFrame,
    spectral_cols: list[str],
    wavelengths: list[float],
    target_col: str,
    group_col: str | None = None,
    model_name: str = "PLSR",
    convert_to_absorbance: bool = False,
    savgol_smooth: bool = True,
    savgol_window: int = 11,
    snv: bool = True,
    msc: bool = False,
    derivative: int = 1,
    detrend: bool = False,
    standardize: bool = True,
    log1p_target: bool = False,
    n_pls_components: int = 16,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
) -> SpectroscopyTrainResult:
    """Train & validate spectral regression pipeline cleanly without test leakage."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    if len(spectral_cols) < 3:
        raise ValueError("At least 3 wavelength columns are required for spectroscopy modeling.")

    clean_df = df.dropna(subset=[target_col]).copy()
    y = pd.to_numeric(clean_df[target_col], errors="coerce").to_numpy(dtype=float)
    valid_y = np.isfinite(y)
    clean_df = clean_df.loc[valid_y]
    y = y[valid_y]
    X = clean_df[spectral_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if len(y) < 15:
        raise ValueError(f"At least 15 complete spectral samples required; got {len(y)}.")

    warnings: list[str] = []
    if log1p_target and np.any(y <= -1.0):
        warnings.append("Disabled log1p target transform because target contains values <= -1.")
        log1p_target = False

    groups = (
        clean_df[group_col].astype(str).to_numpy()
        if group_col and group_col in clean_df.columns
        else None
    )

    if groups is not None and len(np.unique(groups)) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        val_method = f"GroupShuffleSplit + GroupKFold ({group_col})"
    else:
        idx_all = np.arange(len(y))
        train_idx, test_idx = train_test_split(idx_all, test_size=test_size, random_state=random_state)
        val_method = "Untouched Holdout + KFold"

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx] if groups is not None else None

    spec_prep = SpectralPreprocessor(
        convert_to_absorbance=convert_to_absorbance,
        savgol_smooth=savgol_smooth,
        savgol_window=savgol_window,
        snv=snv,
        msc=msc,
        derivative=derivative,
        detrend=detrend,
    )
    base_est = _make_spectral_estimator(
        model_name=model_name,
        n_train=len(X_train),
        n_wavelengths=len(spectral_cols),
        n_pls_components=n_pls_components,
        random_state=random_state,
    )
    est = (
        TransformedTargetRegressor(regressor=base_est, func=np.log1p, inverse_func=np.expm1)
        if log1p_target
        else base_est
    )

    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("spectral_prep", spec_prep),
    ]
    if standardize:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", est))
    pipe = Pipeline(steps)

    if g_train is not None and len(np.unique(g_train)) >= 2:
        n_sp = min(cv_folds, len(np.unique(g_train)))
        cv_obj = GroupKFold(n_splits=n_sp)
        cv_preds = cross_val_predict(pipe, X_train, y_train, groups=g_train, cv=cv_obj, n_jobs=1)
    else:
        n_sp = max(2, min(cv_folds, len(X_train) // 3))
        cv_obj = KFold(n_splits=n_sp, shuffle=True, random_state=random_state)
        cv_preds = cross_val_predict(pipe, X_train, y_train, cv=cv_obj, n_jobs=1)

    cv_preds = np.asarray(cv_preds, dtype=float).ravel()
    cv_metrics = compute_regression_metrics(y_train, cv_preds)

    pipe.fit(X_train, y_train)
    test_pred = np.asarray(pipe.predict(X_test), dtype=float).ravel()
    test_metrics = compute_regression_metrics(y_test, test_pred)

    # Empirical 95% prediction interval from training CV RMSE
    cv_rmse = float(cv_metrics["rmse"] or 0.0)
    ci_half = 1.96 * cv_rmse

    pred_df = pd.DataFrame(
        {
            "sample_index": clean_df.index[test_idx],
            "y_true": y_test,
            "y_pred": np.round(test_pred, 4),
            "residual": np.round(test_pred - y_test, 4),
            "ci95_low": np.round(test_pred - ci_half, 4),
            "ci95_high": np.round(test_pred + ci_half, 4),
        }
    )
    if group_col and group_col in clean_df.columns:
        pred_df[group_col] = clean_df.iloc[test_idx][group_col].to_numpy()

    # Sample curves for raw vs preprocessed visualization (up to 15 spectra)
    sample_take = min(15, X_train.shape[0])
    X_sample_raw = SimpleImputer(strategy="median").fit(X_train).transform(X_train[:sample_take])
    X_sample_prep = pipe.named_steps["spectral_prep"].transform(X_sample_raw)
    if X_sample_prep.shape[1] > len(wavelengths):
        X_sample_prep = X_sample_prep[:, : len(wavelengths)]

    wl_imp_df = _compute_wavelength_importance(pipe, spectral_cols, wavelengths, X_test, y_test)

    prep_parts = []
    if convert_to_absorbance:
        prep_parts.append("Absorbance(-log10 R)")
    if savgol_smooth:
        prep_parts.append(f"SavGol(w={savgol_window})")
    if detrend:
        prep_parts.append("Detrend")
    if msc:
        prep_parts.append("MSC")
    if snv:
        prep_parts.append("SNV")
    if derivative == "multi":
        prep_parts.append("SNV+SG1+SG2")
    elif derivative in (1, 2):
        prep_parts.append(f"Deriv{derivative}")
    if standardize:
        prep_parts.append("StandardScaler")
    if log1p_target:
        prep_parts.append("log1p(y)")

    return SpectroscopyTrainResult(
        model_name=model_name,
        target_col=target_col,
        validation_method=val_method,
        preprocessing_summary=" -> ".join(prep_parts) if prep_parts else "Raw Spectra",
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        n_wavelengths=len(spectral_cols),
        wavelengths=wavelengths,
        spectral_cols=spectral_cols,
        X_raw_sample=X_sample_raw,
        X_preprocessed_sample=X_sample_prep,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        predictions_df=pred_df.reset_index(drop=True),
        wavelength_importance_df=wl_imp_df,
        warnings=warnings,
        pipeline=pipe,
    )


def _load_ossl_modality(
    spec_filename: str,
    spec_prefix: str,
    stride: int = 4,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Shared OSSL ICRAF-ISRIC loader for Vis-NIR reflectance or MIR absorbance scans."""
    lab_cols = [
        "id.layer_local_c",
        "ph.h2o_usda.a268_index",
        "oc_usda.c1059_w.pct",
        "sand.tot_usda.c60_w.pct",
        "silt.tot_usda.c62_w.pct",
        "clay.tot_usda.a334_w.pct",
        "cec_usda.a723_cmolc.kg",
    ]
    site_cols = [
        "id.layer_local_c",
        "loc.country_src_txt",
        "latitude.point_wgs84_dd",
        "longitude.point_wgs84_dd",
    ]
    lab = pd.read_csv(OSSL_DIR / "ossl_soillab_v1.3.csv.gz", usecols=lambda c: c in lab_cols)
    site = pd.read_csv(OSSL_DIR / "ossl_soilsite_v1.3.csv.gz", usecols=lambda c: c in site_cols)

    spec_path = OSSL_DIR / spec_filename
    if not spec_path.exists():
        raise FileNotFoundError(f"OSSL spectral file not found: {spec_path}")

    spec_head = pd.read_csv(spec_path, nrows=1)
    all_spec = sorted(
        [c for c in spec_head.columns if str(c).startswith(spec_prefix)],
        key=lambda s: float(str(s).split(".")[1].split("_")[0]),
    )
    picked_spec = all_spec[:: max(1, int(stride))]
    spec_raw = pd.read_csv(spec_path, usecols=["id.layer_local_c"] + picked_spec)
    # Deduplicate replicate scans per soil layer ID before joining lab targets
    spec_df = spec_raw.groupby("id.layer_local_c", as_index=False)[picked_spec].mean()

    merged = (
        site.merge(lab, on="id.layer_local_c", how="inner")
        .merge(spec_df, on="id.layer_local_c", how="inner")
        .rename(
            columns={
                "id.layer_local_c": "sample_id",
                "loc.country_src_txt": "country",
                "latitude.point_wgs84_dd": "latitude",
                "longitude.point_wgs84_dd": "longitude",
                "ph.h2o_usda.a268_index": "pH",
                "oc_usda.c1059_w.pct": "OC_pct",
                "sand.tot_usda.c60_w.pct": "sand_pct",
                "silt.tot_usda.c62_w.pct": "silt_pct",
                "clay.tot_usda.a334_w.pct": "clay_pct",
                "cec_usda.a723_cmolc.kg": "CEC",
            }
        )
    )
    if max_rows is not None and len(merged) > max_rows:
        merged = merged.sample(n=max_rows, random_state=42).reset_index(drop=True)
    return merged


def load_ossl_visnir_dataset(
    stride: int = 2,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load merged OSSL ICRAF-ISRIC Vis-NIR + lab + country dataset cleanly."""
    return _load_ossl_modality("ossl_visnir_v1.3.csv.gz", "scan_visnir.", stride=stride, max_rows=max_rows)


def load_ossl_mir_dataset(
    stride: int = 4,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load merged OSSL ICRAF-ISRIC Mid-Infrared (MIR) + lab + country dataset cleanly."""
    return _load_ossl_modality("ossl_mir_v1.3.csv.gz", "scan_mir.", stride=stride, max_rows=max_rows)


def load_ossl_fused_dataset(
    visnir_stride: int = 2,
    mir_stride: int = 4,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load aligned OSSL Vis-NIR + MIR + lab + country dataset (n~4,071 soils)."""
    vis_df = load_ossl_visnir_dataset(stride=visnir_stride, max_rows=None)
    mir_df = load_ossl_mir_dataset(stride=mir_stride, max_rows=None)
    mir_cols = [c for c in mir_df.columns if str(c).startswith("scan_mir.")]
    fused = vis_df.merge(mir_df[["sample_id"] + mir_cols], on="sample_id", how="inner")
    if max_rows is not None and len(fused) > max_rows:
        fused = fused.sample(n=max_rows, random_state=42).reset_index(drop=True)
    return fused
