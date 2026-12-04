"""Train & honestly benchmark Soil Spectroscopy v2 models (Vis-NIR & MIR, OSSL v1.3).

Evaluates strictly with zero test leakage across three complementary regimes:
  1. Unseen-Country Generalization: GroupShuffleSplit (20% countries untouched)
     + 5-fold Country GroupKFold inside training countries for SVR C & ensemble weighting.
  2. Held-Out India Validation (n=46-50 Indian soils strictly unseen during fit).
  3. Within-Library 5-Fold CV across the full harmonized OSSL corpus (n~3,672-3,774).

Saves upgraded scikit-learn Pipelines in:
  - models_ext/visnir_models.joblib + models_ext/visnir_meta.json (+ visnir_ref_snv.npy)
  - models_ext/mir_models.joblib    + models_ext/mir_meta.json    (+ mir_ref_snv.npy + demo CSVs)
  - outputs/reports/spectroscopy_model_comparison.csv
  - outputs/plots/spectroscopy_v2_benchmark.png
  - updates outputs/reports/model_registry.json (preserving microbiome entries)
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
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src_ext.spectroscopy_pipeline import (
    LocalSpectralMBLRegressor,
    PLSTransformer,
    SpectralPreprocessor,
    StrideSliceTransformer,
    safe_expm1,
)

DATA_DIR = PROJECT_ROOT / "data_ext" / "ossl_icraf"
MODELS_EXT = PROJECT_ROOT / "models_ext"
OUT_REPORTS = PROJECT_ROOT / "outputs" / "reports"
OUT_PLOTS = PROJECT_ROOT / "outputs" / "plots"
BACKUP_DIR = MODELS_EXT / "_backup_v1_visnir"

MODELS_EXT.mkdir(parents=True, exist_ok=True)
OUT_REPORTS.mkdir(parents=True, exist_ok=True)
OUT_PLOTS.mkdir(parents=True, exist_ok=True)


def _snv_rows(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / np.where(sd < 1e-10, 1.0, sd)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    bias = float(np.mean(y_p - y_t))
    sd = float(np.std(y_t, ddof=1)) if len(y_t) > 1 else 0.0
    rpd = float(sd / rmse) if rmse > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "bias": bias, "rpd": rpd}


def _backup_v1_visnir() -> None:
    if BACKUP_DIR.exists():
        return
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("visnir_models.joblib", "visnir_meta.json", "visnir_ref_snv.npy"):
        src = MODELS_EXT / fn
        if src.exists():
            shutil.copy2(src, BACKUP_DIR / fn)


def _build_feature_step(modality: str) -> list[tuple[str, Any]]:
    if modality == "Vis-NIR":
        return [
            ("slice", StrideSliceTransformer(trim_left=25, trim_right=25, stride=2)),
            (
                "prep",
                SpectralPreprocessor(
                    convert_to_absorbance=True,
                    savgol_smooth=False,
                    savgol_window=11,
                    savgol_poly=2,
                    snv=True,
                    msc=False,
                    derivative="multi",
                    detrend=False,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    # MIR absorbance
    return [
        ("slice", StrideSliceTransformer(trim_left=25, trim_right=0, stride=4)),
        (
            "prep",
            SpectralPreprocessor(
                convert_to_absorbance=False,
                savgol_smooth=False,
                savgol_window=9,
                savgol_poly=2,
                snv=True,
                msc=False,
                derivative="multi",
                detrend=False,
            ),
        ),
        ("scaler", StandardScaler()),
    ]


def _make_base_learners(svr_c: float = 40.0) -> dict[str, Any]:
    return {
        "Ridge200": Ridge(alpha=200.0),
        "PLS35_XGB": Pipeline(
            [
                ("pls", PLSTransformer(n_components=35)),
                (
                    "xgb",
                    XGBRegressor(
                        n_estimators=260,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        random_state=42,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
        "SVR": SVR(C=svr_c, epsilon=0.05, kernel="rbf"),
        "LocalMBL": LocalSpectralMBLRegressor(k_neighbors=120, n_pca=40, ridge_alpha=15.0),
    }


def _wrap_target(est: Any, use_log: bool) -> Any:
    if not use_log:
        return est
    return TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=safe_expm1)


def _fit_blend_weights(Z_oof: np.ndarray, y_work: np.ndarray) -> np.ndarray:
    meta = Ridge(alpha=20.0, positive=True)
    meta.fit(Z_oof, y_work)
    w = np.maximum(np.asarray(meta.coef_, dtype=float), 0.0)
    if float(w.sum()) <= 1e-8:
        return np.ones(Z_oof.shape[1], dtype=float) / Z_oof.shape[1]
    return w / float(w.sum())


def _build_raw_pipeline(
    modality: str,
    weights: np.ndarray,
    svr_c: float,
    use_log: bool,
    base_names: list[str],
) -> Pipeline:
    learners = _make_base_learners(svr_c=svr_c)
    voted = VotingRegressor(
        estimators=[(name, learners[name]) for name in base_names],
        weights=weights.tolist(),
    )
    steps = _build_feature_step(modality) + [("model", _wrap_target(voted, use_log))]
    return Pipeline(steps)


def train_modality(
    modality: str,
    spec_file: str,
    spec_prefix: str,
    model_out: Path,
    meta_out: Path,
    ref_out: Path,
    demo_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"\n==================== TRAINING {modality} v2 ====================", flush=True)
    site = pd.read_csv(
        DATA_DIR / "ossl_soilsite_v1.3.csv.gz",
        usecols=["id.layer_local_c", "loc.country_src_txt", "latitude.point_wgs84_dd", "longitude.point_wgs84_dd"],
        low_memory=False,
    )
    lab = pd.read_csv(
        DATA_DIR / "ossl_soillab_v1.3.csv.gz",
        usecols=[
            "id.layer_local_c",
            "ph.h2o_usda.a268_index",
            "oc_usda.c1059_w.pct",
            "clay.tot_usda.a334_w.pct",
            "sand.tot_usda.c60_w.pct",
        ],
        low_memory=False,
    )
    spec_raw = pd.read_csv(DATA_DIR / spec_file, low_memory=False)
    spec_cols = sorted(
        [c for c in spec_raw.columns if c.startswith(spec_prefix)],
        key=lambda s: int(s.split(".")[1].split("_")[0]),
    )
    spec_grp = spec_raw.groupby("id.layer_local_c", as_index=False)[spec_cols].mean()

    df = (
        site.merge(lab, on="id.layer_local_c", how="inner")
        .merge(spec_grp, on="id.layer_local_c", how="inner")
        .dropna(subset=spec_cols[:10])
        .reset_index(drop=True)
    )
    X_all_raw = df[spec_cols].interpolate(axis=1, limit_direction="both").to_numpy(dtype=np.float64)
    countries_all = df["loc.country_src_txt"].fillna("UNKNOWN").to_numpy()
    is_india_all = countries_all == "India"

    # Save 3-sample India demo files cleanly
    india_df = df.loc[is_india_all].dropna(
        subset=[
            "ph.h2o_usda.a268_index",
            "oc_usda.c1059_w.pct",
            "clay.tot_usda.a334_w.pct",
            "sand.tot_usda.c60_w.pct",
        ]
    )
    demo_sub = india_df.iloc[:3].copy()
    demo_sub[["id.layer_local_c"] + spec_cols].rename(columns={"id.layer_local_c": "sample_id"}).to_csv(
        MODELS_EXT / f"{demo_prefix}_india_demo_spectra.csv", index=False
    )
    demo_sub[
        [
            "id.layer_local_c",
            "latitude.point_wgs84_dd",
            "longitude.point_wgs84_dd",
            "ph.h2o_usda.a268_index",
            "oc_usda.c1059_w.pct",
            "clay.tot_usda.a334_w.pct",
            "sand.tot_usda.c60_w.pct",
        ]
    ].rename(
        columns={
            "id.layer_local_c": "sample_id",
            "ph.h2o_usda.a268_index": "actual_pH",
            "oc_usda.c1059_w.pct": "actual_OC_pct",
            "clay.tot_usda.a334_w.pct": "actual_clay_pct",
            "sand.tot_usda.c60_w.pct": "actual_sand_pct",
        }
    ).to_csv(MODELS_EXT / f"{demo_prefix}_india_demo_truth.csv", index=False)

    # SNV reference & 95th-pct nearest different-country OOD threshold
    X_snv_ref = _snv_rows(X_all_raw).astype(np.float32)
    dmat = cdist(X_snv_ref, X_snv_ref, metric="euclidean")
    dmat[countries_all[:, None] == countries_all[None, :]] = np.inf
    ood_thr_95 = float(np.percentile(np.min(dmat, axis=1), 95))
    np.save(ref_out, X_snv_ref)

    # Precompute deterministic preprocessed features once for fast inner OOF CV tuning
    prep_pipe = Pipeline(_build_feature_step(modality)[:-1])  # slice + prep (no scaler yet)
    X_feat_all = prep_pipe.transform(X_all_raw).astype(np.float32)
    base_names = ["Ridge200", "PLS35_XGB", "SVR", "LocalMBL"]

    target_specs = [
        ("pH", "ph.h2o_usda.a268_index", False, 2.5, 11.0, None),
        ("OC_pct", "oc_usda.c1059_w.pct", True, 0.0, 25.0, 12.0),
        ("clay_pct", "clay.tot_usda.a334_w.pct", False, 0.0, 100.0, 100.0),
        ("sand_pct", "sand.tot_usda.c60_w.pct", False, 0.0, 100.0, 100.0),
    ]

    comparison_rows: list[dict[str, Any]] = []
    saved_models: dict[str, Any] = {}
    meta_targets: dict[str, Any] = {}

    for tname, col, use_log, cmin, cmax, upper_cap in target_specs:
        t0 = time.perf_counter()
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(vals) & (vals >= 0.0)
        if upper_cap is not None:
            mask &= vals <= upper_cap

        Xm = X_feat_all[mask]
        Xm_raw = X_all_raw[mask]
        y_orig = vals[mask]
        y_work = np.log1p(y_orig) if use_log else y_orig
        cs = countries_all[mask]
        ind_mask = is_india_all[mask]

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        tr_i, te_i = next(gss.split(Xm, y_work, cs))
        gkf = GroupKFold(n_splits=5)
        kf5 = KFold(n_splits=5, shuffle=True, random_state=42)

        # Dummy baseline
        dum = DummyRegressor(strategy="mean")
        dum_te = dum.fit(Xm[tr_i], y_orig[tr_i]).predict(Xm[te_i])
        dum_m = _metrics(y_orig[te_i], dum_te)

        # Standardize strictly inside folds using Pipeline([StandardScaler, model])
        inv = (lambda z: np.expm1(np.clip(z, -20.0, 20.0))) if use_log else (lambda z: z)

        # 1. Select SVR C in {40.0, 80.0} strictly via training Country GroupKFold
        svr_cands = {}
        for c_val in (40.0, 80.0):
            svr_p = Pipeline([("sc", StandardScaler()), ("m", SVR(C=c_val, epsilon=0.05, kernel="rbf"))])
            p_oof_w = cross_val_predict(svr_p, Xm[tr_i], y_work[tr_i], groups=cs[tr_i], cv=gkf, n_jobs=4).ravel()
            svr_cands[c_val] = (p_oof_w, r2_score(y_orig[tr_i], inv(p_oof_w)))
        best_svr_c = max(svr_cands, key=lambda c: svr_cands[c][1])

        # 2. Country GroupKFold OOF for all 4 base learners inside tr_i
        learners = _make_base_learners(svr_c=best_svr_c)
        oof_tr_w: dict[str, np.ndarray] = {}
        te_pred_w: dict[str, np.ndarray] = {}
        kf_full_w: dict[str, np.ndarray] = {}

        for bname in base_names:
            pipe = Pipeline([("sc", StandardScaler()), ("m", learners[bname])])
            if bname == "SVR":
                p_oof_w = svr_cands[best_svr_c][0]
            else:
                p_oof_w = cross_val_predict(pipe, Xm[tr_i], y_work[tr_i], groups=cs[tr_i], cv=gkf, n_jobs=4).ravel()
            oof_tr_w[bname] = p_oof_w

            pipe.fit(Xm[tr_i], y_work[tr_i])
            te_pred_w[bname] = pipe.predict(Xm[te_i]).ravel()

            kf_full_w[bname] = cross_val_predict(pipe, Xm, y_work, cv=kf5, n_jobs=4).ravel()

            m_cv = _metrics(y_orig[tr_i], np.clip(inv(p_oof_w), cmin, cmax))
            m_te = _metrics(y_orig[te_i], np.clip(inv(te_pred_w[bname]), cmin, cmax))
            m_kf = _metrics(y_orig, np.clip(inv(kf_full_w[bname]), cmin, cmax))
            comparison_rows.append(
                {
                    "modality": modality,
                    "target": tname,
                    "model": f"{bname}(C={int(best_svr_c)})" if bname == "SVR" else bname,
                    "n_samples": int(len(y_orig)),
                    "country_cv_r2": round(m_cv["r2"], 4),
                    "country_cv_rmse": round(m_cv["rmse"], 4),
                    "country_test_r2": round(m_te["r2"], 4),
                    "country_test_rmse": round(m_te["rmse"], 4),
                    "within_lib_5cv_r2": round(m_kf["r2"], 4),
                    "within_lib_5cv_rmse": round(m_kf["rmse"], 4),
                }
            )

        # 3. Leak-free ensemble weights fitted strictly inside tr_i Country-CV OOF
        Z_oof_tr = np.column_stack([oof_tr_w[b] for b in base_names])
        Z_te = np.column_stack([te_pred_w[b] for b in base_names])
        Z_kf = np.column_stack([kf_full_w[b] for b in base_names])

        # Nested inner check of ensemble inside tr_i (fit Ridge positive meta inside each Country fold)
        nested_cv_w = cross_val_predict(Ridge(alpha=20.0, positive=True), Z_oof_tr, y_work[tr_i], groups=cs[tr_i], cv=gkf).ravel()
        w_tr = _fit_blend_weights(Z_oof_tr, y_work[tr_i])
        ens_te_raw = _build_raw_pipeline(modality, w_tr, best_svr_c, use_log, base_names)
        ens_te_raw.fit(Xm_raw[tr_i], y_orig[tr_i])
        p_te_ens = np.clip(ens_te_raw.predict(Xm_raw[te_i]).ravel(), cmin, cmax)

        m_ens_cv = _metrics(y_orig[tr_i], np.clip(inv(nested_cv_w), cmin, cmax))
        m_ens_te = _metrics(y_orig[te_i], p_te_ens)
        m_ens_kf = _metrics(y_orig, np.clip(inv(Z_kf @ w_tr), cmin, cmax))

        # 4. Held-out India check (weights & estimators fitted strictly on non-India soils!)
        oof_nonind_w = []
        for bname in base_names:
            pipe = Pipeline([("sc", StandardScaler()), ("m", _make_base_learners(best_svr_c)[bname])])
            p_ni = cross_val_predict(pipe, Xm[~ind_mask], y_work[~ind_mask], groups=cs[~ind_mask], cv=gkf, n_jobs=4).ravel()
            oof_nonind_w.append(p_ni)
        w_nonind = _fit_blend_weights(np.column_stack(oof_nonind_w), y_work[~ind_mask])
        ens_ind_raw = _build_raw_pipeline(modality, w_nonind, best_svr_c, use_log, base_names)
        ens_ind_raw.fit(Xm_raw[~ind_mask], y_orig[~ind_mask])
        p_india_ens = np.clip(ens_ind_raw.predict(Xm_raw[ind_mask]).ravel(), cmin, cmax)
        m_india = _metrics(y_orig[ind_mask], p_india_ens)

        # 5. Final full-corpus OOF weights + full-corpus deployment Pipeline
        oof_all_w = [
            cross_val_predict(
                Pipeline([("sc", StandardScaler()), ("m", _make_base_learners(best_svr_c)[bname])]),
                Xm,
                y_work,
                groups=cs,
                cv=gkf,
                n_jobs=4,
            ).ravel()
            for bname in base_names
        ]
        w_full = _fit_blend_weights(np.column_stack(oof_all_w), y_work)
        final_pipe = _build_raw_pipeline(modality, w_full, best_svr_c, use_log, base_names)
        final_pipe.fit(Xm_raw, y_orig)

        weight_dict = {b: round(float(w_full[idx]), 4) for idx, b in enumerate(base_names)}
        best_label = f"Ensemble(Ridge+PLS_XGB+SVR_C{int(best_svr_c)}+MBL)"

        comparison_rows.append(
            {
                "modality": modality,
                "target": tname,
                "model": "Ensemble_v2",
                "n_samples": int(len(y_orig)),
                "country_cv_r2": round(m_ens_cv["r2"], 4),
                "country_cv_rmse": round(m_ens_cv["rmse"], 4),
                "country_test_r2": round(m_ens_te["r2"], 4),
                "country_test_rmse": round(m_ens_te["rmse"], 4),
                "within_lib_5cv_r2": round(m_ens_kf["r2"], 4),
                "within_lib_5cv_rmse": round(m_ens_kf["rmse"], 4),
            }
        )

        saved_models[tname] = {
            "mode": "pipeline_raw",
            "estimator": final_pipe,
            "use_log1p": False,  # TransformedTargetRegressor inside final_pipe returns original scale
            "log1p_internal": use_log,
            "clip_min": cmin,
            "clip_max": cmax,
            "best_name": best_label,
            "weights": weight_dict,
        }

        meta_targets[tname] = {
            "best_model": best_label,
            "weights": weight_dict,
            "svr_c": int(best_svr_c),
            "use_log1p": use_log,
            "n_samples_total": int(len(y_orig)),
            "n_countries_total": int(len(np.unique(cs))),
            "n_train_country_split": int(len(tr_i)),
            "n_test_country_split": int(len(te_i)),
            "n_india": int(ind_mask.sum()),
            "dummy_test_r2": round(dum_m["r2"], 4),
            "dummy_test_rmse": round(dum_m["rmse"], 4),
            "country_cv_r2": round(m_ens_cv["r2"], 4),
            "country_cv_rmse": round(m_ens_cv["rmse"], 4),
            "country_cv_mae": round(m_ens_cv["mae"], 4),
            "country_test_r2": round(m_ens_te["r2"], 4),
            "country_test_rmse": round(m_ens_te["rmse"], 4),
            "country_test_mae": round(m_ens_te["mae"], 4),
            "country_test_rpd": round(m_ens_te["rpd"], 2),
            "india_holdout_r2": round(m_india["r2"], 4),
            "india_holdout_rmse": round(m_india["rmse"], 4),
            "india_holdout_mae": round(m_india["mae"], 4),
            "within_lib_5cv_r2": round(m_ens_kf["r2"], 4),
            "within_lib_5cv_rmse": round(m_ens_kf["rmse"], 4),
            "within_lib_5cv_rpd": round(m_ens_kf["rpd"], 2),
        }

        print(
            f"  [{modality} | {tname:8s}] n={len(y_orig)} | SVR_C={int(best_svr_c)} | w={weight_dict}\n"
            f"     CntryCV R2={m_ens_cv['r2']:+.4f} (RMSE={m_ens_cv['rmse']:.4f}) | "
            f"CntryTest R2={m_ens_te['r2']:+.4f} (RMSE={m_ens_te['rmse']:.4f}, RPD={m_ens_te['rpd']:.2f})\n"
            f"     India Holdout R2={m_india['r2']:+.4f} (RMSE={m_india['rmse']:.4f}) | "
            f"WithinLib 5CV R2={m_ens_kf['r2']:+.4f} (RMSE={m_ens_kf['rmse']:.4f}) [{time.perf_counter()-t0:.1f}s]",
            flush=True,
        )

    joblib.dump(saved_models, model_out, compress=3)
    meta_doc = {
        "model_version": "2.0",
        "modality": modality,
        "dataset": f"OSSL ICRAF_ISRIC v1.3 ({modality})",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "preprocessing": "Absorbance(-log10 R for VisNIR) + SNV + SG1 + SG2 -> StandardScaler -> Country-OOF Weighted Ensemble",
        "n_total_aligned_spectra": int(len(df)),
        "n_countries_total": int(df["loc.country_src_txt"].nunique()),
        "n_india_total": int(is_india_all.sum()),
        "n_wavelengths": int(len(spec_cols)),
        "spectral_columns": spec_cols,
        "ood_threshold_95_snv": round(ood_thr_95, 4),
        "targets": meta_targets,
    }
    meta_out.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    return comparison_rows, meta_doc


def _make_benchmark_plot(vis_meta: dict[str, Any], mir_meta: dict[str, Any]) -> None:
    targets = ["pH", "OC_pct", "clay_pct", "sand_pct"]
    labels = ["pH", "Organic Carbon (%)", "Clay (%)", "Sand (%)"]
    vis_cntry = [vis_meta["targets"][t]["country_test_r2"] for t in targets]
    mir_cntry = [mir_meta["targets"][t]["country_test_r2"] for t in targets]
    vis_lib = [vis_meta["targets"][t]["within_lib_5cv_r2"] for t in targets]
    mir_lib = [mir_meta["targets"][t]["within_lib_5cv_r2"] for t in targets]

    x = np.arange(len(targets))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    b1 = ax.bar(x - 1.5 * w, vis_cntry, width=w, label="Vis-NIR v2 (Unseen Countries)", color="#60a5fa")
    b2 = ax.bar(x - 0.5 * w, vis_lib, width=w, label="Vis-NIR v2 (Within-Library 5-CV)", color="#1d4ed8")
    b3 = ax.bar(x + 0.5 * w, mir_cntry, width=w, label="MIR v2 (Unseen Countries)", color="#34d399")
    b4 = ax.bar(x + 1.5 * w, mir_lib, width=w, label="MIR v2 (Within-Library 5-CV)", color="#047857")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Coefficient of Determination ($R^2$)")
    ax.set_title("OSSL v1.3 Spectroscopy v2 Generalization: Unseen Countries vs Within-Library 5-CV")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "spectroscopy_v2_benchmark.png")
    plt.close(fig)


def _update_registry(vis_meta: dict[str, Any], mir_meta: dict[str, Any]) -> None:
    reg_path = OUT_REPORTS / "model_registry.json"
    registry: list[dict[str, Any]] = []
    if reg_path.exists():
        try:
            loaded = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                registry = [r for r in loaded if not str(r.get("run_id", "")).startswith("v2_spec_")]
        except Exception:
            registry = []

    now_iso = datetime.now(timezone.utc).isoformat()
    for mod_key, meta, artifact_rel, n_feat in [
        ("visnir", vis_meta, "models_ext/visnir_models.joblib", 1539),
        ("mir", mir_meta, "models_ext/mir_models.joblib", 1257),
    ]:
        for tname, info in meta["targets"].items():
            registry.append(
                {
                    "run_id": f"v2_spec_{mod_key}_{tname}",
                    "module": "spectroscopy",
                    "stage": f"Spectroscopy v2 ({meta['modality']} Full OSSL Ensemble)",
                    "model_name": f"{meta['modality']} + {info['best_model']}",
                    "target": tname,
                    "task_type": "regression",
                    "validation_method": "Country GroupShuffleSplit + 5-Fold Country GroupKFold + India Holdout + Within-Lib 5-Fold CV",
                    "dataset_name": meta["dataset"],
                    "n_train": info["n_train_country_split"],
                    "n_test": info["n_test_country_split"],
                    "n_features": n_feat,
                    "preprocessing": meta["preprocessing"],
                    "hyperparameters": {"weights": info["weights"], "svr_c": info["svr_c"], "log1p_target": info["use_log1p"]},
                    "cv_metrics": {
                        "n_samples": info["n_train_country_split"],
                        "r2": info["country_cv_r2"],
                        "rmse": info["country_cv_rmse"],
                        "mae": info["country_cv_mae"],
                    },
                    "test_metrics": {
                        "n_samples": info["n_test_country_split"],
                        "r2": info["country_test_r2"],
                        "rmse": info["country_test_rmse"],
                        "mae": info["country_test_mae"],
                        "rpd": info["country_test_rpd"],
                    },
                    "within_lib_5cv_metrics": {
                        "n_samples": info["n_samples_total"],
                        "r2": info["within_lib_5cv_r2"],
                        "rmse": info["within_lib_5cv_rmse"],
                        "rpd": info["within_lib_5cv_rpd"],
                    },
                    "india_holdout_metrics": {
                        "n_samples": info["n_india"],
                        "r2": info["india_holdout_r2"],
                        "rmse": info["india_holdout_rmse"],
                        "mae": info["india_holdout_mae"],
                    },
                    "model_artifact_path": artifact_rel,
                    "is_leakage_free": True,
                    "notes": (
                        f"CountryCV R2={info['country_cv_r2']:.4f}, CountryTest R2={info['country_test_r2']:.4f}, "
                        f"India R2={info['india_holdout_r2']:.4f}, WithinLib 5CV R2={info['within_lib_5cv_r2']:.4f}."
                    ),
                    "timestamp": now_iso,
                }
            )
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def main() -> None:
    _backup_v1_visnir()
    rows_vis, vis_meta = train_modality(
        modality="Vis-NIR",
        spec_file="ossl_visnir_v1.3.csv.gz",
        spec_prefix="scan_visnir.",
        model_out=MODELS_EXT / "visnir_models.joblib",
        meta_out=MODELS_EXT / "visnir_meta.json",
        ref_out=MODELS_EXT / "visnir_ref_snv.npy",
        demo_prefix="visnir",
    )
    rows_mir, mir_meta = train_modality(
        modality="MIR",
        spec_file="ossl_mir_v1.3.csv.gz",
        spec_prefix="scan_mir.",
        model_out=MODELS_EXT / "mir_models.joblib",
        meta_out=MODELS_EXT / "mir_meta.json",
        ref_out=MODELS_EXT / "mir_ref_snv.npy",
        demo_prefix="mir",
    )
    comp_df = pd.DataFrame(rows_vis + rows_mir)
    comp_df.to_csv(OUT_REPORTS / "spectroscopy_model_comparison.csv", index=False)
    _make_benchmark_plot(vis_meta, mir_meta)
    _update_registry(vis_meta, mir_meta)
    print("\nSaved Vis-NIR v2, MIR v2, spectroscopy_model_comparison.csv, benchmark plot, and model_registry.json.")


if __name__ == "__main__":
    main()
