"""Train and honestly validate Vis-NIR Soil Spectroscopy ML models (OSSL ICRAF_ISRIC v1.3).

Evaluates strictly with:
  1. 5-fold GroupKFold by country (unseen countries, excluding India) for model selection
  2. Strictly held-out India evaluation (n=46-50 real Indian soil profiles)
Saves final deployment models (fitted on all valid samples), spectral metadata,
OOD distance threshold, and a small India demo CSV into models_ext/.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_ext" / "ossl_icraf"
MODELS_EXT = PROJECT_ROOT / "models_ext"
MODELS_EXT.mkdir(parents=True, exist_ok=True)


def preprocess_spectra(X_raw: np.ndarray, mode: str) -> np.ndarray:
    """Apply deterministic row-wise spectral preprocessing (no cross-sample leakage)."""
    def _snv(A: np.ndarray) -> np.ndarray:
        mu = A.mean(axis=1, keepdims=True)
        sd = A.std(axis=1, keepdims=True)
        return (A - mu) / np.where(sd == 0, 1.0, sd)

    if mode == "snv_refl":
        return _snv(X_raw)
    X_abs = -np.log10(np.clip(X_raw, 1e-4, None))
    X_snv = _snv(X_abs)
    X_sg1 = _snv(savgol_filter(X_abs, window_length=15, polyorder=2, deriv=1, axis=1))
    if mode == "sg1":
        return X_sg1
    if mode == "abs+sg1":
        return np.hstack([X_snv, X_sg1])
    raise ValueError(f"Unknown spectral mode: {mode}")


def main() -> None:
    site = pd.read_csv(DATA_DIR / "ossl_soilsite_v1.3.csv.gz", low_memory=False)
    lab = pd.read_csv(DATA_DIR / "ossl_soillab_v1.3.csv.gz", low_memory=False)
    vis = pd.read_csv(DATA_DIR / "ossl_visnir_v1.3.csv.gz", low_memory=False)

    spec_cols = sorted(
        [c for c in vis.columns if c.startswith("scan_visnir.")],
        key=lambda s: int(s.split(".")[1].split("_")[0]),
    )
    vis_grp = vis.groupby("id.layer_local_c")[spec_cols].mean().reset_index()

    df = (
        site[["id.layer_local_c", "loc.country_src_txt", "latitude.point_wgs84_dd", "longitude.point_wgs84_dd"]]
        .merge(lab, on="id.layer_local_c")
        .merge(vis_grp, on="id.layer_local_c")
        .dropna(subset=spec_cols[:10])
        .copy()
    )
    X_all_raw = df[spec_cols].interpolate(axis=1, limit_direction="both").to_numpy(dtype=float)
    countries_all = df["loc.country_src_txt"].fillna("UNKNOWN").to_numpy()
    is_india_all = countries_all == "India"

    # Save 3 real Indian soil demo samples (with ground-truth lab values stored separately in demo_truth)
    india_df = df.loc[is_india_all].copy()
    demo_subset = india_df.dropna(subset=["ph.h2o_usda.a268_index", "oc_usda.c1059_w.pct", "clay.tot_usda.a334_w.pct", "sand.tot_usda.c60_w.pct"]).iloc[:3].copy()
    demo_spectra = demo_subset[["id.layer_local_c"] + spec_cols].rename(columns={"id.layer_local_c": "sample_id"})
    demo_spectra.to_csv(MODELS_EXT / "visnir_india_demo_spectra.csv", index=False)
    demo_truth = demo_subset[
        ["id.layer_local_c", "latitude.point_wgs84_dd", "longitude.point_wgs84_dd",
         "ph.h2o_usda.a268_index", "oc_usda.c1059_w.pct", "clay.tot_usda.a334_w.pct", "sand.tot_usda.c60_w.pct"]
    ].rename(columns={
        "id.layer_local_c": "sample_id",
        "ph.h2o_usda.a268_index": "actual_pH",
        "oc_usda.c1059_w.pct": "actual_OC_pct",
        "clay.tot_usda.a334_w.pct": "actual_clay_pct",
        "sand.tot_usda.c60_w.pct": "actual_sand_pct",
    })
    demo_truth.to_csv(MODELS_EXT / "visnir_india_demo_truth.csv", index=False)

    # Save SNV reference matrix & 95th-pct nearest-different-country OOD threshold (vectorized cdist)
    from scipy.spatial.distance import cdist

    X_snv_ref = preprocess_spectra(X_all_raw, "snv_refl").astype(np.float32)
    dmat = cdist(X_snv_ref, X_snv_ref, metric="euclidean")
    same_country = countries_all[:, None] == countries_all[None, :]
    dmat[same_country] = np.inf
    nn_dists = np.min(dmat, axis=1)
    ood_thr_95 = float(np.percentile(nn_dists, 95))
    np.save(MODELS_EXT / "visnir_ref_snv.npy", X_snv_ref)

    specs = [
        ("pH", "ph.h2o_usda.a268_index", "abs+sg1", False, None, [("PLS_25", PLSRegression(n_components=25)), ("PLS_30", PLSRegression(n_components=30)), ("Ridge_10", Ridge(alpha=10.0))]),
        ("OC_pct", "oc_usda.c1059_w.pct", "snv_refl", True, 12.0, [("PLS_20", PLSRegression(n_components=20)), ("PLS_25", PLSRegression(n_components=25)), ("Ridge_10", Ridge(alpha=10.0))]),
        ("sand_pct", "sand.tot_usda.c60_w.pct", "abs+sg1", False, None, [("PLS_20", PLSRegression(n_components=20)), ("PLS_30", PLSRegression(n_components=30)), ("Ridge_10", Ridge(alpha=10.0))]),
        ("clay_pct", "clay.tot_usda.a334_w.pct", "abs+sg1", False, None, [("PLS_20", PLSRegression(n_components=20)), ("PLS_30", PLSRegression(n_components=30)), ("Ridge_10", Ridge(alpha=10.0))]),
    ]

    fitted_models = {}
    metrics_summary = {}

    for tname, col, mode, use_log1p, max_cap, candidates in specs:
        mask = df[col].notna().to_numpy().copy()
        if max_cap is not None:
            mask = mask & (df[col].to_numpy() <= max_cap)

        X_feat = preprocess_spectra(X_all_raw[mask], mode)
        y_orig = df.loc[mask, col].to_numpy(dtype=float)
        y_work = np.log1p(y_orig) if use_log1p else y_orig
        c_sub = countries_all[mask]
        ind_sub = is_india_all[mask]

        X_tr, y_tr_w, y_tr_o, c_tr = X_feat[~ind_sub], y_work[~ind_sub], y_orig[~ind_sub], c_sub[~ind_sub]
        X_in, y_in_o = X_feat[ind_sub], y_orig[ind_sub]

        gkf = GroupKFold(n_splits=5)
        best_score = -np.inf
        best_cand = None
        best_cv = {}

        # Model selection strictly via non-India Country GroupKFold (zero leakage into India!)
        for mlabel, estimator in candidates:
            oof = np.zeros_like(y_tr_w)
            for ti, vi in gkf.split(X_tr, y_tr_w, c_tr):
                est = joblib.loads(joblib.dumps(estimator)) if False else estimator.__class__(**estimator.get_params())
                est.fit(X_tr[ti], y_tr_w[ti])
                oof[vi] = np.ravel(est.predict(X_tr[vi]))
            pred_o = np.expm1(np.clip(oof, 0, None)) if use_log1p else oof
            cv_r2 = float(r2_score(y_tr_o, pred_o))
            cv_rmse = float(np.sqrt(mean_squared_error(y_tr_o, pred_o)))
            cv_mae = float(mean_absolute_error(y_tr_o, pred_o))
            if cv_r2 > best_score:
                best_score = cv_r2
                best_cand = (mlabel, estimator)
                best_cv = {"country_cv_r2": round(cv_r2, 4), "country_cv_rmse": round(cv_rmse, 4), "country_cv_mae": round(cv_mae, 4)}

        # Evaluate winner on strictly held-out India (never touched during selection!)
        mlabel, best_est = best_cand
        est_non_ind = best_est.__class__(**best_est.get_params())
        est_non_ind.fit(X_tr, y_tr_w)
        ind_pred_w = np.ravel(est_non_ind.predict(X_in))
        ind_pred_o = np.expm1(np.clip(ind_pred_w, 0, None)) if use_log1p else ind_pred_w

        ind_metrics = {
            "india_n": int(len(y_in_o)),
            "india_r2": round(float(r2_score(y_in_o, ind_pred_o)), 4),
            "india_rmse": round(float(np.sqrt(mean_squared_error(y_in_o, ind_pred_o))), 4),
            "india_mae": round(float(mean_absolute_error(y_in_o, ind_pred_o)), 4),
        }

        # Final deployment model fit on ALL valid ICRAF_ISRIC samples
        est_final = best_est.__class__(**best_est.get_params())
        est_final.fit(X_feat, y_work)
        fitted_models[tname] = {
            "estimator": est_final,
            "mode": mode,
            "use_log1p": use_log1p,
            "clip_min": float(max(0.0, y_orig.min())) if tname != "pH" else 3.0,
            "clip_max": 11.0 if tname == "pH" else (100.0 if "pct" in tname else float(y_orig.max())),
        }
        metrics_summary[tname] = {
            "selected_model": mlabel,
            "spectral_preprocessing": mode,
            "log1p_target": use_log1p,
            "mineral_cap_pct": max_cap,
            "n_train_total": int(len(y_orig)),
            **best_cv,
            **ind_metrics,
        }
        print(f"{tname:8s} | {mlabel:8s} ({mode:8s}) | CountryCV R2={best_cv['country_cv_r2']:.3f} RMSE={best_cv['country_cv_rmse']:.3f} | India(n={ind_metrics['india_n']}) R2={ind_metrics['india_r2']:.3f} RMSE={ind_metrics['india_rmse']:.3f}")

    joblib.dump(fitted_models, MODELS_EXT / "visnir_models.joblib", compress=3)
    meta = {
        "dataset": "Open Soil Spectral Library (OSSL v1.3) — ICRAF_ISRIC",
        "source_url": "https://zenodo.org/records/23815431",
        "license": "CC-BY-4.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "spectral_columns": spec_cols,
        "n_bands": len(spec_cols),
        "wavelength_range_nm": [350, 2500],
        "ood_threshold_95_snv": round(ood_thr_95, 4),
        "targets": metrics_summary,
    }
    (MODELS_EXT / "visnir_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved models_ext/visnir_models.joblib & visnir_meta.json | OOD_95=", round(ood_thr_95, 2))


if __name__ == "__main__":
    main()
