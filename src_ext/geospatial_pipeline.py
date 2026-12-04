"""Spatial Soil Mapping Pipeline for Punjab Soil Health Card & Geospatial Uploads.

Supports CSV, GeoJSON, and Zipped ESRI Shapefiles (.shp + .dbf in pure Python),
enforces coordinate-grouped & spatial-block validation to eliminate replicate-GPS
leakage, benchmarks spatial models (RF, ExtraTrees, GBR, XGBoost, Kriging/GP, KNN),
and generates labeled Observed / Predicted / Interpolated / Missing-data grids.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import struct
from typing import Any
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.neighbors import BallTree, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src_ext.model_evaluation import compute_regression_metrics
from src_ext.model_interpretation import compute_feature_importance_df


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUNJAB_CSV_PATH = PROJECT_ROOT / "data_ext" / "punjab_shc" / "punjab_amritsar_shc.csv"
EARTH_RADIUS_KM = 6371.0

SPATIAL_MODELS = [
    "Adaptive Spatial Ensemble (AnisoKernel+ET+SVR)",
    "Anisotropic Spatial Kernel (IDW+RBF)",
    "ExtraTrees",
    "KNN_Distance",
    "KNN_Uniform",
    "Kriging (GaussianProcess)",
    "RandomForest",
    "GradientBoosting",
    "MeanBaseline",
] + (["XGBoost"] if HAS_XGBOOST else [])


def _read_dbf_bytes(dbf_bytes: bytes) -> pd.DataFrame:
    """Pure-Python ESRI .dbf reader supporting C, N, F, D, L fields."""
    buf = io.BytesIO(dbf_bytes)
    header = buf.read(32)
    if len(header) < 32:
        return pd.DataFrame()
    num_records, header_len, record_len = struct.unpack("<4xIHH20x", header)
    fields: list[tuple[str, str, int]] = []
    while buf.tell() < header_len - 1:
        fdesc = buf.read(32)
        if not fdesc or fdesc[0] == 0x0D:
            break
        name = fdesc[:11].split(b"\x00")[0].decode("latin1", errors="replace").strip()
        ftype = chr(fdesc[11])
        flen = int(fdesc[16])
        fields.append((name, ftype, flen))

    buf.seek(header_len)
    rows: list[dict[str, Any]] = []
    for _ in range(num_records):
        rec = buf.read(record_len)
        if len(rec) < record_len:
            break
        if rec[0:1] == b"*":
            continue  # deleted record
        pos = 1
        row: dict[str, Any] = {}
        for name, ftype, flen in fields:
            raw = rec[pos : pos + flen].decode("latin1", errors="replace").strip()
            pos += flen
            if ftype in ("N", "F"):
                try:
                    row[name] = float(raw) if raw not in ("", ".") else np.nan
                except ValueError:
                    row[name] = np.nan
            elif ftype == "L":
                row[name] = raw.upper() in ("T", "Y", "1")
            else:
                row[name] = raw
        rows.append(row)
    return pd.DataFrame(rows)


def _read_shp_centroids(shp_bytes: bytes) -> list[tuple[float, float]]:
    """Pure-Python ESRI .shp reader returning (lon, lat) point or bounding centroid."""
    coords: list[tuple[float, float]] = []
    if len(shp_bytes) < 100:
        return coords
    pos = 100
    n = len(shp_bytes)
    while pos + 8 <= n:
        _, content_words = struct.unpack(">II", shp_bytes[pos : pos + 8])
        pos += 8
        content_len = content_words * 2
        if pos + content_len > n:
            break
        rec = shp_bytes[pos : pos + content_len]
        pos += content_len
        if len(rec) < 4:
            coords.append((np.nan, np.nan))
            continue
        stype = struct.unpack("<i", rec[:4])[0]
        if stype == 1 and len(rec) >= 20:  # Point
            x, y = struct.unpack("<dd", rec[4:20])
            coords.append((float(x), float(y)))
        elif stype in (3, 5, 8, 11, 13, 15, 21, 23, 25, 28) and len(rec) >= 36:
            xmin, ymin, xmax, ymax = struct.unpack("<dddd", rec[4:36])
            coords.append((0.5 * (xmin + xmax), 0.5 * (ymin + ymax)))
        else:
            coords.append((np.nan, np.nan))
    return coords


def _geojson_to_df(obj: dict[str, Any]) -> pd.DataFrame:
    features = obj.get("features", []) if isinstance(obj, dict) else []
    rows: list[dict[str, Any]] = []
    for feat in features:
        props = dict(feat.get("properties") or {})
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        gcoords = geom.get("coordinates")
        lon, lat = np.nan, np.nan
        if gtype == "Point" and isinstance(gcoords, (list, tuple)) and len(gcoords) >= 2:
            lon, lat = float(gcoords[0]), float(gcoords[1])
        elif isinstance(gcoords, list) and gcoords:
            # Flatten nested coordinate rings to compute centroid
            pts: list[tuple[float, float]] = []

            def _walk(item: Any) -> None:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) >= 2
                    and isinstance(item[0], (int, float))
                    and isinstance(item[1], (int, float))
                ):
                    pts.append((float(item[0]), float(item[1])))
                elif isinstance(item, (list, tuple)):
                    for sub in item:
                        _walk(sub)

            _walk(gcoords)
            if pts:
                lon = float(np.mean([p[0] for p in pts]))
                lat = float(np.mean([p[1] for p in pts]))
        props.setdefault("latitude", lat)
        props.setdefault("longitude", lon)
        rows.append(props)
    return pd.DataFrame(rows)


def load_geospatial_input(file_obj: Any, filename: str | None = None) -> pd.DataFrame:
    """Load CSV, GeoJSON (.geojson/.json), or zipped Shapefile (.zip) into DataFrame."""
    name = (filename or getattr(file_obj, "name", "") or "").lower()
    if isinstance(file_obj, (str, Path)):
        p = Path(file_obj)
        name = p.name.lower()
        raw_bytes = p.read_bytes()
    else:
        raw_bytes = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()

    if name.endswith((".geojson", ".json")):
        obj = json.loads(raw_bytes.decode("utf-8"))
        return _geojson_to_df(obj)

    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = zf.namelist()
            shp_names = [n for n in names if n.lower().endswith(".shp") and not n.startswith("__MACOSX")]
            dbf_names = [n for n in names if n.lower().endswith(".dbf") and not n.startswith("__MACOSX")]
            if not shp_names:
                raise ValueError("Zip archive does not contain a .shp Shapefile.")
            pts = _read_shp_centroids(zf.read(shp_names[0]))
            df = _read_dbf_bytes(zf.read(dbf_names[0])) if dbf_names else pd.DataFrame(index=range(len(pts)))
            if len(df) != len(pts):
                n_min = min(len(df), len(pts))
                df = df.iloc[:n_min].copy()
                pts = pts[:n_min]
            if "longitude" not in df.columns:
                df["longitude"] = [p[0] for p in pts]
            if "latitude" not in df.columns:
                df["latitude"] = [p[1] for p in pts]
            return df

    # Default: CSV
    return pd.read_csv(io.BytesIO(raw_bytes))


def load_punjab_shc_dataset() -> pd.DataFrame:
    """Load the bundled Punjab Ajnala SHC dataset."""
    return pd.read_csv(PUNJAB_CSV_PATH)


def detect_geo_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Find latitude and longitude columns cleanly."""
    lower = {str(c).lower().strip(): str(c) for c in df.columns}
    lat_c = next((lower[k] for k in ("latitude", "lat", "y", "latitude.point_wgs84_dd") if k in lower), None)
    lon_c = next((lower[k] for k in ("longitude", "lon", "lng", "long", "x", "longitude.point_wgs84_dd") if k in lower), None)
    return lat_c, lon_c


def assign_spatial_groups(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    n_blocks: int = 8,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series]:
    """Assign exact duplicate-coordinate group IDs AND contiguous spatial block IDs."""
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    coord_group = lat.round(5).astype(str) + "_" + lon.round(5).astype(str)

    # Spatial KMeans blocks on projected metric coords so contiguous areas stay together
    coords = np.column_stack([lat.to_numpy(dtype=float), lon.to_numpy(dtype=float)])
    valid = np.isfinite(coords).all(axis=1)
    blocks = np.zeros(len(df), dtype=int)
    if valid.sum() >= 6:
        lat0 = float(np.mean(coords[valid, 0]))
        lon0 = float(np.mean(coords[valid, 1]))
        scale_lon = 111.32 * np.cos(np.radians(lat0))
        xy = np.column_stack(
            [
                (coords[valid, 0] - lat0) * 110.57,
                (coords[valid, 1] - lon0) * max(scale_lon, 1e-3),
            ]
        )
        n_unique = len(np.unique(xy, axis=0))
        k = max(2, min(n_blocks, n_unique, valid.sum() // 2))
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        blocks[valid] = km.fit_predict(xy)

    block_series = pd.Series([f"block_{b}" for b in blocks], index=df.index)
    return coord_group, block_series


def safe_expm1(z: Any) -> Any:
    """Invert log1p predictions safely without overflow."""
    return np.expm1(np.clip(z, -10.0, 12.0))


class RadiansToDegTransformer(TransformerMixin, BaseEstimator):
    """Convert [lat_rad, lon_rad] query coordinates to degrees cleanly inside saved Pipelines."""

    def fit(self, X: Any, y: Any = None) -> "RadiansToDegTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.degrees(np.asarray(X, dtype=float))


class SpatialCoordinateFeaturizer(TransformerMixin, BaseEstimator):
    """Project (lat, lon) degrees into median-centered metric km + multi-angle paleochannel axes."""

    def __init__(self, include_covariates: bool = False) -> None:
        self.include_covariates = include_covariates
        self.lat0_: float = 0.0
        self.lon0_: float = 0.0
        self.cos_lat0_: float = 1.0

    def fit(self, X: Any, y: Any = None) -> "SpatialCoordinateFeaturizer":
        arr = np.asarray(X, dtype=float)
        self.lat0_ = float(np.nanmedian(arr[:, 0]))
        self.lon0_ = float(np.nanmedian(arr[:, 1]))
        self.cos_lat0_ = max(float(np.cos(np.radians(self.lat0_))), 1e-3)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        y_km = (arr[:, 0] - self.lat0_) * 110.574
        x_km = (arr[:, 1] - self.lon0_) * (111.320 * self.cos_lat0_)
        r_km = np.hypot(x_km, y_km)
        rot_30 = 0.8660254 * x_km + 0.5 * y_km
        rot_60 = 0.5 * x_km + 0.8660254 * y_km
        rot_120 = -0.5 * x_km + 0.8660254 * y_km
        rot_150 = -0.8660254 * x_km + 0.5 * y_km
        spatial_feats = np.column_stack([x_km, y_km, r_km, rot_30, rot_60, rot_120, rot_150])
        if self.include_covariates and arr.shape[1] > 2:
            return np.hstack([spatial_feats, arr[:, 2:]])
        return spatial_feats


class AnisoSpatialKernelRegressor(RegressorMixin, BaseEstimator):
    """Anisotropic multi-scale Gaussian + power-IDW interpolator with prior-mean distance shrinkage."""

    def __init__(
        self,
        theta_deg: float = 30.0,
        aspect: float = 1.8,
        bw_local: float = 0.45,
        bw_regional: float = 1.25,
        k_long: int = 50,
        idw_power: float = 2.0,
        shrink_range_km: float = 2.8,
        agg_coords: bool = True,
        weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
    ) -> None:
        self.theta_deg = theta_deg
        self.aspect = aspect
        self.bw_local = bw_local
        self.bw_regional = bw_regional
        self.k_long = k_long
        self.idw_power = idw_power
        self.shrink_range_km = shrink_range_km
        self.agg_coords = agg_coords
        self.weights = weights

    def _project(self, X_xy: np.ndarray) -> np.ndarray:
        th = np.radians(float(self.theta_deg))
        c, s = np.cos(th), np.sin(th)
        u = c * X_xy[:, 0] + s * X_xy[:, 1]
        v = (-s * X_xy[:, 0] + c * X_xy[:, 1]) * float(self.aspect)
        return np.column_stack([u, v])

    def fit(self, X: Any, y: Any) -> "AnisoSpatialKernelRegressor":
        X_xy = np.asarray(X, dtype=float)[:, :2]
        y_arr = np.asarray(y, dtype=float).ravel()
        self.prior_mean_ = float(np.mean(y_arr))
        if self.agg_coords:
            key = np.round(X_xy, 4)
            tmp = pd.DataFrame({"kx": key[:, 0], "ky": key[:, 1], "x": X_xy[:, 0], "y": X_xy[:, 1], "t": y_arr})
            g = tmp.groupby(["kx", "ky"], as_index=False)[["x", "y", "t"]].mean()
            self.X_raw_ = g[["x", "y"]].to_numpy()
            self.y_tr_ = g["t"].to_numpy()
        else:
            self.X_raw_ = X_xy
            self.y_tr_ = y_arr
        self.X_aniso_ = self._project(self.X_raw_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_xy = np.asarray(X, dtype=float)[:, :2]
        Z_te = self._project(X_xy)
        d = cdist(Z_te, self.X_aniso_, metric="euclidean")
        d2 = d * d
        d_raw = cdist(X_xy, self.X_raw_, metric="euclidean")
        d_min = np.min(d_raw, axis=1)

        W1 = np.exp(-d2 / (2.0 * float(self.bw_local) ** 2)) + 1e-12
        p1 = (W1 @ self.y_tr_) / W1.sum(axis=1)

        k = min(int(self.k_long), len(self.y_tr_))
        nn_idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        nn_d = np.take_along_axis(d, nn_idx, axis=1)
        w_idw = 1.0 / ((nn_d + 0.15) ** float(self.idw_power))
        p2 = np.sum(w_idw * self.y_tr_[nn_idx], axis=1) / np.sum(w_idw, axis=1)

        W3 = np.exp(-d2 / (2.0 * float(self.bw_regional) ** 2)) + 1e-12
        p3 = (W3 @ self.y_tr_) / W3.sum(axis=1)

        w1, w2, w3 = self.weights
        raw = w1 * p1 + w2 * p2 + w3 * p3
        alpha = np.exp(-(d_min / max(float(self.shrink_range_km), 0.25)) ** 2)
        return alpha * raw + (1.0 - alpha) * self.prior_mean_


def _make_spatial_estimator(model_name: str, random_state: int = 42, use_covariates: bool = False) -> Any:
    if model_name == "MeanBaseline":
        return DummyRegressor(strategy="mean")
    if model_name == "Anisotropic Spatial Kernel (IDW+RBF)":
        return AnisoSpatialKernelRegressor(theta_deg=30.0, aspect=1.8, bw_local=0.45, bw_regional=1.25, k_long=50)
    if model_name == "Adaptive Spatial Ensemble (AnisoKernel+ET+SVR)":
        et = ExtraTreesRegressor(n_estimators=320, min_samples_leaf=10, random_state=random_state, n_jobs=1)
        svr = Pipeline([("sc", RobustScaler()), ("m", SVR(C=2.5, gamma="scale", epsilon=0.04))])
        if use_covariates:
            return VotingRegressor([("et", et), ("svr", svr)], weights=[0.65, 0.35])
        ak = AnisoSpatialKernelRegressor(theta_deg=30.0, aspect=1.8, bw_local=0.45, bw_regional=1.25, k_long=50)
        return VotingRegressor([("aniso", ak), ("et", et), ("svr", svr)], weights=[0.60, 0.25, 0.15])
    if model_name == "KNN_Uniform":
        return Pipeline([("sc", RobustScaler()), ("m", KNeighborsRegressor(n_neighbors=20, weights="uniform", metric="euclidean"))])
    if model_name == "KNN_Distance":
        return Pipeline([("sc", RobustScaler()), ("m", KNeighborsRegressor(n_neighbors=45, weights="distance", metric="euclidean"))])
    if model_name == "Kriging (GaussianProcess)":
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
            length_scale=0.5, length_scale_bounds=(0.05, 10.0), nu=1.5
        ) + WhiteKernel(noise_level=0.35, noise_level_bounds=(0.02, 5.0))
        return Pipeline(
            [
                ("sc", RobustScaler()),
                (
                    "m",
                    GaussianProcessRegressor(
                        kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=random_state
                    ),
                ),
            ]
        )
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=220, max_depth=8, min_samples_leaf=10, random_state=random_state, n_jobs=1
        )
    if model_name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=320, min_samples_leaf=10, random_state=random_state, n_jobs=1
        )
    if model_name == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=140, learning_rate=0.04, max_depth=3, min_samples_leaf=12, subsample=0.8, random_state=random_state
        )
    if model_name == "XGBoost" and HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.04,
            min_child_weight=12,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported spatial model: {model_name}")


@dataclass
class SpatialTrainResult:
    model_name: str
    target_col: str
    validation_method: str
    n_total: int
    n_unique_coords: int
    n_train: int
    n_test: int
    max_reliable_km: float
    cv_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    baseline_test_metrics: dict[str, Any]
    observed_df: pd.DataFrame
    predicted_test_df: pd.DataFrame
    interpolation_grid_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    recommended_samples_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: list[str] = field(default_factory=list)
    pipeline: Any = None


def _estimate_spatial_uncertainty(
    pipe: Pipeline,
    X_raw: np.ndarray,
    model_name: str,
    fallback_rmse: float,
    nearest_km: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate point-wise uncertainty using GP std or ensemble variance + distance."""
    model = pipe.named_steps["model"]
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_
    X_trans = pipe[:-1].transform(X_raw)
    if model_name == "Kriging (GaussianProcess)" and isinstance(model, Pipeline) and "m" in model.named_steps:
        _, std = model.named_steps["m"].predict(model[:-1].transform(X_trans), return_std=True)
        return np.asarray(std, dtype=float)
    if model_name == "Kriging (GaussianProcess)" and hasattr(model, "predict"):
        try:
            _, std = model.predict(X_trans, return_std=True)
            return np.asarray(std, dtype=float)
        except TypeError:
            pass
    if hasattr(model, "estimators_") and isinstance(model.estimators_, list) and model.estimators_:
        tree_preds = np.vstack([np.asarray(t.predict(X_trans), dtype=float).ravel() for t in model.estimators_])
        ens_std = np.std(tree_preds, axis=0)
        base = np.hypot(ens_std, max(fallback_rmse * 0.5, 1e-6))
    else:
        base = np.full(len(X_raw), max(fallback_rmse, 1e-6), dtype=float)

    if nearest_km is not None:
        base = base * (1.0 + 0.15 * np.clip(nearest_km, 0.0, 20.0))
    return base


def recommend_next_sampling_sites(
    grid_df: pd.DataFrame,
    max_reliable_km: float = 3.0,
    n_recommendations: int = 12,
    min_separation_km: float = 1.5,
) -> pd.DataFrame:
    """Identify spread-out high-uncertainty & sparse GPS pins for targeted wet-lab testing."""
    if grid_df is None or grid_df.empty:
        return pd.DataFrame(
            columns=["priority_rank", "latitude", "longitude", "priority_score", "nearest_obs_km", "uncertainty_std", "reason"]
        )

    cands = grid_df[grid_df["nearest_obs_km"] >= 0.4].copy()
    # Keep boundary/near-footprint points (exclude far empty corners > 2.2 * radius)
    cands = cands[cands["nearest_obs_km"] <= max(max_reliable_km * 2.2, 5.0)].copy()
    if cands.empty:
        cands = grid_df.copy()

    u_max = float(cands["uncertainty_std"].max()) or 1.0
    d_max = float(cands["nearest_obs_km"].max()) or 1.0
    cands["priority_score"] = (cands["uncertainty_std"] / u_max) * 0.55 + (cands["nearest_obs_km"] / d_max) * 0.45
    cands = cands.sort_values("priority_score", ascending=False)

    picked: list[dict[str, Any]] = []
    picked_rad: list[tuple[float, float]] = []
    for row in cands.itertuples():
        lat_r, lon_r = np.radians(float(row.latitude)), np.radians(float(row.longitude))
        too_close = False
        for p_lat, p_lon in picked_rad:
            dlat = lat_r - p_lat
            dlon = lon_r - p_lon
            a = np.sin(dlat / 2) ** 2 + np.cos(p_lat) * np.cos(lat_r) * np.sin(dlon / 2) ** 2
            dist_km = 2.0 * EARTH_RADIUS_KM * float(np.arcsin(np.sqrt(min(1.0, a))))
            if dist_km < min_separation_km:
                too_close = True
                break
        if too_close:
            continue
        picked_rad.append((lat_r, lon_r))
        zone = "Coverage gap edge" if float(row.nearest_obs_km) > max_reliable_km else "High local uncertainty"
        picked.append(
            {
                "priority_rank": len(picked) + 1,
                "latitude": float(row.latitude),
                "longitude": float(row.longitude),
                "priority_score": round(float(row.priority_score), 3),
                "nearest_obs_km": float(row.nearest_obs_km),
                "uncertainty_std": float(row.uncertainty_std),
                "reason": f"{zone} ({float(row.nearest_obs_km):.1f} km from nearest card)",
            }
        )
        if len(picked) >= n_recommendations:
            break

    return pd.DataFrame(picked)


def train_and_evaluate_spatial(
    df: pd.DataFrame,
    target_col: str,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    covariate_cols: list[str] | None = None,
    model_name: str = "Adaptive Spatial Ensemble (AnisoKernel+ET+SVR)",
    validation_mode: str = "coordinate_grouped",
    n_blocks: int = 8,
    grid_resolution: int = 24,
    max_reliable_km: float = 3.0,
    test_size: float = 0.2,
    cv_folds: int = 5,
    log1p_target: bool = False,
    random_state: int = 42,
) -> SpatialTrainResult:
    """Train & evaluate leakage-free spatial model with Observed/Predicted/Interpolated grid."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    if lat_col not in df.columns or lon_col not in df.columns:
        raise ValueError(f"Coordinate columns '{lat_col}', '{lon_col}' not found.")

    clean = df.copy()
    clean[lat_col] = pd.to_numeric(clean[lat_col], errors="coerce")
    clean[lon_col] = pd.to_numeric(clean[lon_col], errors="coerce")
    clean[target_col] = pd.to_numeric(clean[target_col], errors="coerce")
    clean = clean.dropna(subset=[lat_col, lon_col, target_col]).copy()
    clean = clean[
        clean[lat_col].between(-90.0, 90.0) & clean[lon_col].between(-180.0, 180.0)
    ].copy()

    if len(clean) < 15:
        raise ValueError(f"At least 15 valid geolocated rows required; got {len(clean)}.")

    coord_grp, block_grp = assign_spatial_groups(clean, lat_col, lon_col, n_blocks=n_blocks, random_state=random_state)
    n_unique_coords = int(coord_grp.nunique())
    warnings: list[str] = []
    if n_unique_coords < len(clean):
        warnings.append(
            f"Detected {len(clean)} rows across {n_unique_coords} unique GPS locations. "
            "Grouped spatial splitting is enforced so replicate samples at the same location never leak across splits."
        )

    use_covs = bool(covariate_cols)
    cov_list = [c for c in (covariate_cols or []) if c in clean.columns and c not in {lat_col, lon_col, target_col}]
    feature_cols = [lat_col, lon_col] + cov_list
    X = clean[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = clean[target_col].to_numpy(dtype=float)

    groups = block_grp.to_numpy() if validation_mode == "spatial_block" else coord_grp.to_numpy()
    val_label = (
        f"Spatial Block GroupShuffleSplit + GroupKFold ({n_blocks} blocks)"
        if validation_mode == "spatial_block"
        else "Coordinate-Grouped GroupShuffleSplit + GroupKFold"
    )

    if len(np.unique(groups)) < 3:
        raise ValueError("Need at least 3 distinct spatial locations/blocks for grouped spatial validation.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]

    base_est = _make_spatial_estimator(model_name, random_state=random_state, use_covariates=use_covs and bool(cov_list))
    if log1p_target and np.all(y_train > -1.0):
        final_est: Any = TransformedTargetRegressor(regressor=base_est, func=np.log1p, inverse_func=safe_expm1)
    else:
        final_est = base_est

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("spatial_feats", SpatialCoordinateFeaturizer(include_covariates=use_covs)),
            ("model", final_est),
        ]
    )

    n_sp = max(2, min(cv_folds, len(np.unique(g_train))))
    cv_obj = GroupKFold(n_splits=n_sp)
    # Subsample GP CV training only if huge dataset (> 900 train rows) to keep interactive speed crisp
    cv_preds = cross_val_predict(pipe, X_train, y_train, groups=g_train, cv=cv_obj, n_jobs=1)
    cv_metrics = compute_regression_metrics(y_train, cv_preds)

    pipe.fit(X_train, y_train)
    test_pred = np.asarray(pipe.predict(X_test), dtype=float).ravel()
    test_metrics = compute_regression_metrics(y_test, test_pred)

    # Mean baseline evaluated on identical test split
    dummy = DummyRegressor(strategy="mean").fit(X_train[:, :2], y_train)
    baseline_metrics = compute_regression_metrics(y_test, dummy.predict(X_test[:, :2]))

    fallback_rmse = float(cv_metrics["rmse"] or 0.0)
    test_std = _estimate_spatial_uncertainty(pipe, X_test, model_name, fallback_rmse)

    meta_cols = [c for c in ("district", "block", "village", "sample_no") if c in clean.columns]

    observed_df = pd.DataFrame(
        {
            "latitude": clean.iloc[train_idx][lat_col].to_numpy(),
            "longitude": clean.iloc[train_idx][lon_col].to_numpy(),
            "value": y_train,
            "point_type": "Observed sample",
            "spatial_block": block_grp.iloc[train_idx].to_numpy(),
        }
    )
    for mc in meta_cols:
        observed_df[mc] = clean.iloc[train_idx][mc].to_numpy()

    predicted_test_df = pd.DataFrame(
        {
            "latitude": clean.iloc[test_idx][lat_col].to_numpy(),
            "longitude": clean.iloc[test_idx][lon_col].to_numpy(),
            "y_true": y_test,
            "y_pred": np.round(test_pred, 4),
            "residual": np.round(test_pred - y_test, 4),
            "uncertainty_std": np.round(test_std, 4),
            "point_type": "Predicted location",
            "spatial_block": block_grp.iloc[test_idx].to_numpy(),
        }
    )
    for mc in meta_cols:
        predicted_test_df[mc] = clean.iloc[test_idx][mc].to_numpy()

    # Interpolation Grid over bounding box using ONLY coordinates (guarding against rare one-sided GPS typo outliers)
    lat_vals = clean[lat_col].to_numpy(dtype=float)
    lon_vals = clean[lon_col].to_numpy(dtype=float)
    lat_q01, lat_q99 = float(np.percentile(lat_vals, 1)), float(np.percentile(lat_vals, 99))
    lon_q01, lon_q99 = float(np.percentile(lon_vals, 1)), float(np.percentile(lon_vals, 99))
    lat_span98 = max(lat_q99 - lat_q01, 1e-4)
    lon_span98 = max(lon_q99 - lon_q01, 1e-4)
    lat_min = (lat_q01 - 0.015) if (lat_q01 - float(lat_vals.min())) > 0.25 * lat_span98 else float(lat_vals.min())
    lat_max = (lat_q99 + 0.015) if (float(lat_vals.max()) - lat_q99) > 0.25 * lat_span98 else float(lat_vals.max())
    lon_min = (lon_q01 - 0.015) if (lon_q01 - float(lon_vals.min())) > 0.25 * lon_span98 else float(lon_vals.min())
    lon_max = (lon_q99 + 0.015) if (float(lon_vals.max()) - lon_q99) > 0.25 * lon_span98 else float(lon_vals.max())
    lat_grid = np.linspace(lat_min, lat_max, grid_resolution)
    lon_grid = np.linspace(lon_min, lon_max, grid_resolution)
    glon, glat = np.meshgrid(lon_grid, lat_grid)
    flat_lat = glat.ravel()
    flat_lon = glon.ravel()

    grid_X = np.full((len(flat_lat), X.shape[1]), np.nan, dtype=float)
    grid_X[:, 0] = flat_lat
    grid_X[:, 1] = flat_lon

    tree = BallTree(np.radians(np.column_stack([clean[lat_col], clean[lon_col]])), metric="haversine")
    dists_rad, _ = tree.query(np.radians(np.column_stack([flat_lat, flat_lon])), k=1)
    nearest_km = dists_rad[:, 0] * EARTH_RADIUS_KM

    raw_grid_pred = np.asarray(pipe.predict(grid_X), dtype=float).ravel()
    grid_std = _estimate_spatial_uncertainty(pipe, grid_X, model_name, fallback_rmse, nearest_km=nearest_km)

    in_footprint = nearest_km <= max_reliable_km
    grid_df = pd.DataFrame(
        {
            "latitude": np.round(flat_lat, 6),
            "longitude": np.round(flat_lon, 6),
            "predicted_value": np.where(in_footprint, np.round(raw_grid_pred, 4), np.nan),
            "nearest_obs_km": np.round(nearest_km, 2),
            "uncertainty_std": np.round(grid_std, 4),
            "point_type": np.where(in_footprint, "Interpolated region", "Missing data region"),
        }
    )

    rec_df = recommend_next_sampling_sites(grid_df, max_reliable_km=max_reliable_km, n_recommendations=12)

    if use_covs and cov_list:
        warnings.append(
            "Spatial grid sets optional non-spatial covariates to training medians; grid colors primarily reflect spatial coordinates."
        )

    feat_names = feature_cols
    imp_df = compute_feature_importance_df(
        pipe, X_test, y_test, feature_names=feat_names, scoring="r2", random_state=random_state
    )

    return SpatialTrainResult(
        model_name=model_name,
        target_col=target_col,
        validation_method=val_label,
        n_total=int(len(clean)),
        n_unique_coords=n_unique_coords,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        max_reliable_km=max_reliable_km,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        baseline_test_metrics=baseline_metrics,
        observed_df=observed_df,
        predicted_test_df=predicted_test_df,
        interpolation_grid_df=grid_df,
        feature_importance_df=imp_df,
        recommended_samples_df=rec_df,
        warnings=warnings,
        pipeline=pipe,
    )
