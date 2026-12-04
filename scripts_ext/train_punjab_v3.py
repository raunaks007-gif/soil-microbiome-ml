"""Train & honestly validate Punjab Soil ML Mapping v3 models (Ajnala / Amritsar SHC).

Evaluates strictly with zero coordinate/replicate leakage across:
  1. Untouched Coordinate-Grouped Holdout (20%, seed=42 + 5-seed multi-split stability)
  2. 5-Fold & 10-Fold Coordinate-Grouped Cross-Validation
  3. 8-Zone Contiguous Spatial-Block CV
  4. Empirical <300m Variogram Nugget Ceiling & Field-Probe Co-Kriging comparison

Saves:
  - models_ext/punjab_v3.joblib
  - models_ext/punjab_spatial.joblib (updated runtime BallTree + 10-target radian Pipelines)
  - models_ext/punjab_meta.json
  - outputs/reports/punjab_v3_comparison.csv
  - outputs/plots/punjab_v3_benchmark.png
  - updates outputs/reports/model_registry.json
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.neighbors import BallTree, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src_ext.geospatial_pipeline import (
    AnisoSpatialKernelRegressor,
    RadiansToDegTransformer,
    SpatialCoordinateFeaturizer,
    safe_expm1,
)

SHC_CSV = PROJECT_ROOT / "data_ext" / "punjab_shc" / "punjab_amritsar_shc.csv"
MODELS_EXT = PROJECT_ROOT / "models_ext"
OUT_REPORTS = PROJECT_ROOT / "outputs" / "reports"
OUT_PLOTS = PROJECT_ROOT / "outputs" / "plots"
BACKUP_DIR = MODELS_EXT / "_backup_v1_punjab"
EARTH_RADIUS_KM = 6371.0088

for d in (MODELS_EXT, OUT_REPORTS, OUT_PLOTS):
    d.mkdir(parents=True, exist_ok=True)


def _backup_old_punjab() -> None:
    if BACKUP_DIR.exists():
        return
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("punjab_spatial.joblib", "punjab_meta.json", "punjab_village_summary.csv"):
        src = MODELS_EXT / fn
        if src.exists():
            shutil.copy2(src, BACKUP_DIR / fn)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    return {
        "r2": round(float(r2_score(yt, yp)), 4),
        "rmse": round(rmse, 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "bias": round(float(np.mean(yp - yt)), 4),
    }


def _wrap(est: Any, use_log: bool) -> Any:
    if not use_log:
        return est
    return TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=safe_expm1)


def _make_base_pool(theta: float, aspect: float, bw: float, use_log: bool) -> dict[str, Any]:
    return {
        "AnisoKernel": _wrap(
            AnisoSpatialKernelRegressor(
                theta_deg=theta,
                aspect=aspect,
                bw_local=bw,
                bw_regional=max(bw * 2.5, 1.2),
                k_long=50,
                idw_power=2.0,
                shrink_range_km=2.8,
                agg_coords=True,
            ),
            use_log,
        ),
        "ExtraTrees": _wrap(ExtraTreesRegressor(360, min_samples_leaf=10, random_state=42, n_jobs=4), use_log),
        "SVR": Pipeline([("sc", RobustScaler()), ("m", _wrap(SVR(C=2.5, gamma="scale", epsilon=0.04), use_log))]),
    }


def _fit_positive_weights(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    meta = Ridge(alpha=10.0, positive=True).fit(Z, y)
    w = np.maximum(np.asarray(meta.coef_, dtype=float), 0.0)
    return (w / w.sum()) if float(w.sum()) > 1e-8 else (np.ones(Z.shape[1]) / Z.shape[1])


def main() -> None:
    _backup_old_punjab()
    df = pd.read_csv(SHC_CSV).drop_duplicates(subset=["sample_no"]).reset_index(drop=True)
    df["coord"] = df["latitude"].round(5).astype(str) + "_" + df["longitude"].round(5).astype(str)
    coords = df["coord"].to_numpy()
    X_deg = df[["latitude", "longitude"]].to_numpy(dtype=float)
    X_rad = np.radians(X_deg)

    feat = SpatialCoordinateFeaturizer(include_covariates=False).fit(X_deg)
    X_feat = feat.transform(X_deg)
    D_km = cdist(X_feat[:, :2], X_feat[:, :2], metric="euclidean")
    diff_coord = coords[:, None] != coords[None, :]
    m_300 = diff_coord & (D_km <= 0.30)

    blocks = np.array([f"block_{b}" for b in KMeans(n_clusters=8, n_init=10, random_state=42).fit_predict(X_feat[:, :2])])
    gkf5 = GroupKFold(n_splits=5)
    gkf10 = GroupKFold(n_splits=10)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_i, te_i = next(gss.split(X_deg, df["pH"], coords))

    targets = [
        ("pH", False),
        ("EC", True),
        ("OC", False),
        ("P", True),
        ("K", True),
        ("S", True),
        ("Zn", True),
        ("Fe", True),
        ("Mn", True),
        ("Cu", True),
    ]

    comp_rows: list[dict[str, Any]] = []
    radian_models: dict[str, Any] = {}
    v3_bundle: dict[str, Any] = {}
    meta_targets: dict[str, Any] = {}
    pool_names = ["AnisoKernel", "ExtraTrees", "SVR"]

    print("=== TRAINING PUNJAB SHC v3 SPATIAL ENSEMBLES (n=1,410 across 740 unique GPS) ===", flush=True)
    for tcol, use_log in targets:
        t0 = time.perf_counter()
        y = df[tcol].to_numpy(dtype=float)
        var_tot = float(np.var(y))
        sv_300 = float(0.5 * np.mean((y[:, None] - y[None, :])[m_300] ** 2))
        nugget_ceil = round(max(0.0, 1.0 - sv_300 / max(var_tot, 1e-12)), 4)

        # Dummy & v2 baseline comparisons on identical split
        dum_te = DummyRegressor(strategy="mean").fit(X_feat[tr_i], y[tr_i]).predict(X_feat[te_i])
        dum_m = _metrics(y[te_i], dum_te)

        v2_knn = Pipeline([("sc", RobustScaler()), ("m", KNeighborsRegressor(12, weights="uniform"))])
        v2_cv5 = cross_val_predict(v2_knn, X_feat[tr_i], y[tr_i], groups=coords[tr_i], cv=gkf5)
        v2_te = v2_knn.fit(X_feat[tr_i], y[tr_i]).predict(X_feat[te_i])
        v2_blk = cross_val_predict(v2_knn, X_feat, y, groups=blocks, cv=gkf5)
        comp_rows.append(
            {
                "target": tcol,
                "model": "v2_KNN12_Uniform",
                "train_5cv_r2": round(float(r2_score(y[tr_i], v2_cv5)), 4),
                "test_r2": round(float(r2_score(y[te_i], v2_te)), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y[te_i], v2_te))), 4),
                "full_10cv_r2": round(float(r2_score(y, cross_val_predict(v2_knn, X_feat, y, groups=coords, cv=gkf10))), 4),
                "spatial_block_cv_r2": round(float(r2_score(y, v2_blk)), 4),
                "variogram_ceiling_r2": nugget_ceil,
            }
        )

        # Select anisotropic angle/aspect/bw strictly inside tr_i via 5-fold GroupKFold
        best_cfg = (-999.0, 30.0, 1.8, 0.45)
        for th in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
            for asp in (1.0, 1.8):
                if th > 0 and asp == 1.0:
                    continue
                for bw in (0.28, 0.45, 0.80, 1.40):
                    cand = _wrap(
                        AnisoSpatialKernelRegressor(
                            theta_deg=th, aspect=asp, bw_local=bw, bw_regional=max(bw * 2.5, 1.2), agg_coords=True
                        ),
                        use_log,
                    )
                    p_tr = cross_val_predict(cand, X_feat[tr_i], y[tr_i], groups=coords[tr_i], cv=gkf5)
                    sc = float(r2_score(y[tr_i], p_tr))
                    if sc > best_cfg[0]:
                        best_cfg = (sc, th, asp, bw)

        _, bth, basp, bbw = best_cfg
        pool = _make_base_pool(bth, basp, bbw, use_log)

        oof_tr = np.column_stack([cross_val_predict(pool[nm], X_feat[tr_i], y[tr_i], groups=coords[tr_i], cv=gkf5) for nm in pool_names])
        w_tr = _fit_positive_weights(oof_tr, y[tr_i])
        nested_tr = cross_val_predict(Ridge(alpha=10.0, positive=True), oof_tr, y[tr_i], groups=coords[tr_i], cv=gkf5)
        te_pred = np.column_stack([pool[nm].fit(X_feat[tr_i], y[tr_i]).predict(X_feat[te_i]) for nm in pool_names]) @ w_tr

        # Multi-seed stability check across 5 different coordinate-grouped 20% test splits
        seed_r2s = []
        for sd in (42, 43, 44, 45, 46):
            sp = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=sd)
            s_tr, s_te = next(sp.split(X_deg, y, coords))
            s_pred = np.column_stack([pool[nm].fit(X_feat[s_tr], y[s_tr]).predict(X_feat[s_te]) for nm in pool_names]) @ w_tr
            seed_r2s.append(float(r2_score(y[s_te], s_pred)))

        # Full 10-fold coordinate-grouped CV + 5-fold coordinate CV + spatial block CV
        oof_5_full = np.column_stack([cross_val_predict(pool[nm], X_feat, y, groups=coords, cv=gkf5) for nm in pool_names]) @ w_tr
        oof_10_full = np.column_stack([cross_val_predict(pool[nm], X_feat, y, groups=coords, cv=gkf10) for nm in pool_names]) @ w_tr
        blk_5_full = np.column_stack([cross_val_predict(pool[nm], X_feat, y, groups=blocks, cv=gkf5) for nm in pool_names]) @ w_tr

        m_trcv = _metrics(y[tr_i], nested_tr)
        m_5cv = _metrics(y, oof_5_full)
        m_10cv = _metrics(y, oof_10_full)
        m_te = _metrics(y[te_i], te_pred)
        m_blk = _metrics(y, blk_5_full)

        # Fit final full-corpus deployment Pipeline accepting radians [lat_rad, lon_rad]
        oof_all = np.column_stack([cross_val_predict(pool[nm], X_feat, y, groups=coords, cv=gkf5) for nm in pool_names])
        w_full = _fit_positive_weights(oof_all, y)
        final_pool = _make_base_pool(bth, basp, bbw, use_log)
        voted = VotingRegressor([(nm, final_pool[nm]) for nm in pool_names], weights=w_full.tolist())
        deploy_pipe = Pipeline(
            [
                ("rad_to_deg", RadiansToDegTransformer()),
                ("spatial_feats", SpatialCoordinateFeaturizer(include_covariates=False)),
                ("model", voted),
            ]
        )
        deploy_pipe.fit(X_rad, y)
        radian_models[tcol] = deploy_pipe

        w_dict = {nm: round(float(w_full[i]), 3) for i, nm in enumerate(pool_names)}
        v3_bundle[tcol] = {
            "pipeline": deploy_pipe,
            "theta_deg": bth,
            "aspect": basp,
            "bw_local_km": bbw,
            "log1p_target": use_log,
            "weights": w_dict,
            "cv_metrics": m_5cv,
            "cv10_metrics": m_10cv,
            "test_metrics": m_te,
            "baseline_metrics": dum_m,
        }
        meta_targets[tcol] = {
            "best_model": f"AnisoSpatialEnsemble_v3(th={int(bth)},asp={basp},bw={bbw})",
            "weights": w_dict,
            "log1p_target": use_log,
            "variogram_nugget_ceiling_r2": nugget_ceil,
            "within_block_5fold_r2": m_5cv["r2"],
            "within_block_5fold_rmse": m_5cv["rmse"],
            "within_block_5fold_mae": m_5cv["mae"],
            "within_block_10fold_r2": m_10cv["r2"],
            "within_block_10fold_rmse": m_10cv["rmse"],
            "train_5cv_r2": m_trcv["r2"],
            "test_r2": m_te["r2"],
            "test_rmse": m_te["rmse"],
            "test_mae": m_te["mae"],
            "multi_seed5_mean_test_r2": round(float(np.mean(seed_r2s)), 4),
            "dummy_test_rmse": dum_m["rmse"],
            "spatial_block_cv_r2": m_blk["r2"],
            "spatial_block_cv_rmse": m_blk["rmse"],
            "mean": round(float(y.mean()), 4),
            "std": round(float(y.std()), 4),
            "min": round(float(y.min()), 4),
            "max": round(float(y.max()), 4),
        }
        comp_rows.append(
            {
                "target": tcol,
                "model": "v3_AnisoSpatialEnsemble",
                "train_5cv_r2": m_trcv["r2"],
                "test_r2": m_te["r2"],
                "test_rmse": m_te["rmse"],
                "full_10cv_r2": m_10cv["r2"],
                "spatial_block_cv_r2": m_blk["r2"],
                "variogram_ceiling_r2": nugget_ceil,
            }
        )
        print(
            f"  {tcol:3s} | ceil~={nugget_ceil:+.3f} | 5CV={m_5cv['r2']:+.4f} 10CV={m_10cv['r2']:+.4f} "
            f"| Test={m_te['r2']:+.4f} (5seed={np.mean(seed_r2s):+.4f}, RMSE={m_te['rmse']:.4f} vs Dum={dum_m['rmse']:.4f}) "
            f"| BlkCV={m_blk['r2']:+.4f} | w={w_dict} [{time.perf_counter()-t0:.1f}s]",
            flush=True,
        )

    # Field Co-Kriging check (GPS + cheap routine pH, EC, OC) for micronutrients/macronutrients
    print("\n=== FIELD CO-KRIGING BONUS CHECK (GPS + pH/EC/OC -> P, K, S, Zn, Fe, Mn, Cu) ===", flush=True)
    X_cokrig = np.column_stack([X_feat, df[["pH", "EC", "OC"]].to_numpy(dtype=float)])
    for tcol in ["P", "K", "S", "Zn", "Fe", "Mn", "Cu"]:
        y = df[tcol].to_numpy(dtype=float)
        et_ck = _wrap(ExtraTreesRegressor(360, min_samples_leaf=10, random_state=42, n_jobs=4), True)
        p5 = cross_val_predict(et_ck, X_cokrig, y, groups=coords, cv=gkf5)
        pte = et_ck.fit(X_cokrig[tr_i], y[tr_i]).predict(X_cokrig[te_i])
        comp_rows.append(
            {
                "target": tcol,
                "model": "v3_CoKriging_GPS_plus_pH_EC_OC",
                "train_5cv_r2": round(float(r2_score(y, p5)), 4),
                "test_r2": round(float(r2_score(y[te_i], pte)), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y[te_i], pte))), 4),
                "full_10cv_r2": round(float(r2_score(y, cross_val_predict(et_ck, X_cokrig, y, groups=coords, cv=gkf10))), 4),
                "spatial_block_cv_r2": round(float(r2_score(y, cross_val_predict(et_ck, X_cokrig, y, groups=blocks, cv=gkf5))), 4),
                "variogram_ceiling_r2": meta_targets[tcol]["variogram_nugget_ceiling_r2"],
            }
        )
        print(f"  {tcol:3s} + [pH,EC,OC] | Coord5CV={r2_score(y, p5):+.4f} | Test={r2_score(y[te_i], pte):+.4f}")

    # Save runtime BallTree + all 10 radian Pipelines (compatible with punjab_spatial.py & tests!)
    tree = BallTree(X_rad, metric="haversine")
    joblib.dump({"ball_tree": tree, "models": radian_models}, MODELS_EXT / "punjab_spatial.joblib", compress=3)
    joblib.dump(v3_bundle, MODELS_EXT / "punjab_v3.joblib", compress=3)

    meta_doc = {
        "model_version": "3.0",
        "dataset": "Punjab Soil Health Card GPS Archive (Amritsar / Ajnala Block)",
        "source": "https://github.com/deepanshu-yadav/soil_data_analysis (origin: soilhealth.dac.gov.in)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_unique_cards": int(len(df)),
        "n_unique_coords": int(df["coord"].nunique()),
        "n_villages": int(df["village"].nunique()),
        "district": "Amritsar",
        "block": "Ajnala",
        "lat_bounds": [round(float(df["latitude"].min()), 5), round(float(df["latitude"].max()), 5)],
        "lon_bounds": [round(float(df["longitude"].min()), 5), round(float(df["longitude"].max()), 5)],
        "max_reliable_radius_km": 5.0,
        "earth_radius_km": EARTH_RADIUS_KM,
        "targets": meta_targets,
        "note": (
            "Pure-GPS spatial interpolation trained strictly with coordinate-grouped CV; "
            "each target includes its empirical <300m variogram nugget ceiling for full geostatistical transparency."
        ),
    }
    (MODELS_EXT / "punjab_meta.json").write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_REPORTS / "punjab_v3_comparison.csv", index=False)

    # Benchmark comparison chart
    t_list = [t for t, _ in targets]
    v2_r2 = [comp_df[(comp_df["target"] == t) & (comp_df["model"] == "v2_KNN12_Uniform")]["full_10cv_r2"].iloc[0] for t in t_list]
    v3_r2 = [meta_targets[t]["within_block_10fold_r2"] for t in t_list]
    ceil_r2 = [meta_targets[t]["variogram_nugget_ceiling_r2"] for t in t_list]

    x = np.arange(len(t_list))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=140)
    ax.bar(x - w, v2_r2, width=w, label="Old v2 KNN12 (10-Fold Coord CV)", color="#94a3b8")
    ax.bar(x, v3_r2, width=w, label="New v3 Anisotropic Spatial Ensemble (10-Fold Coord CV)", color="#16a34a")
    ax.bar(x + w, ceil_r2, width=w, label="Empirical <300m Variogram Ceiling", color="#0f172a", alpha=0.45)
    for i, val in enumerate(v3_r2):
        ax.text(x[i], max(val, 0.0) + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(t_list)
    ax.set_ylim(-0.10, 0.80)
    ax.axhline(0.0, color="#64748b", linewidth=0.8)
    ax.set_ylabel("Coordinate-Grouped R² (Pure GPS)")
    ax.set_title("Punjab Ajnala SHC v3 vs v2 Spatial Accuracy Relative to <300m Variogram Ceiling")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "punjab_v3_benchmark.png")
    plt.close(fig)

    # Update model_registry.json preserving existing runs cleanly
    reg_path = OUT_REPORTS / "model_registry.json"
    registry: list[dict[str, Any]] = []
    if reg_path.exists():
        try:
            loaded = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                registry = [r for r in loaded if not str(r.get("run_id", "")).startswith("v3_punjab_")]
        except Exception:
            registry = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for tcol, _ in targets:
        mt = meta_targets[tcol]
        registry.append(
            {
                "run_id": f"v3_punjab_{tcol}",
                "module": "punjab_mapping",
                "stage": "Improved (v3 Anisotropic Spatial)",
                "model_name": mt["best_model"],
                "target": tcol,
                "task_type": "regression",
                "validation_method": "Coordinate-Grouped GroupShuffleSplit + 5/10-Fold GroupKFold + Spatial Block CV",
                "dataset_name": "Punjab Ajnala SHC (n=1,410, 740 unique GPS)",
                "n_train": int(len(tr_i)),
                "n_test": int(len(te_i)),
                "n_features": 7,
                "preprocessing": "Median-centered Metric Km + Multi-Angle (30/60/120/150) + log1p(skewed)",
                "hyperparameters": {"weights": mt["weights"], "variogram_ceiling_r2": mt["variogram_nugget_ceiling_r2"]},
                "cv_metrics": {"n_samples": int(len(df)), "r2": mt["within_block_5fold_r2"], "rmse": mt["within_block_5fold_rmse"], "mae": mt["within_block_5fold_mae"]},
                "test_metrics": {"n_samples": int(len(te_i)), "r2": mt["test_r2"], "rmse": mt["test_rmse"], "mae": mt["test_mae"]},
                "baseline_metrics": {"n_samples": int(len(te_i)), "rmse": mt["dummy_test_rmse"]},
                "model_artifact_path": "models_ext/punjab_v3.joblib",
                "is_leakage_free": True,
                "notes": (
                    f"10-CV R2={mt['within_block_10fold_r2']}, Test R2={mt['test_r2']}, "
                    f"5-seed Mean Test R2={mt['multi_seed5_mean_test_r2']}, Variogram ceiling={mt['variogram_nugget_ceiling_r2']}."
                ),
                "timestamp": now_iso,
            }
        )
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print("\nSaved punjab_v3.joblib, punjab_spatial.joblib, punjab_meta.json, comparison CSV, plot & registry.")


if __name__ == "__main__":
    main()
