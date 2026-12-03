"""Phase 2: Train the final Set B + RandomForest microbiome model for deployment.

Fits the model on ALL 5 studies (n=266) for deployment in the Streamlit app.
This is the ONLY new model training allowed (P4). The research LOSO evaluation
results are read from saved files and embedded in model_meta.json — not retrained.

Key difference from the research pipeline:
  - Research: pH tertile cut-offs computed INSIDE each LOSO training fold.
  - Deployment: pooled pH tertile cut-offs computed on ALL 266 samples.
  This is logged in DECISIONS.md and shown in the model card.

Reads hyperparameters from results/tables/best_hyperparameters.json
(most frequently selected across LOSO folds for Set B + RandomForest).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.compositional import clr_transform, aitchison_distance
from src.features import MicrobiomeEnvPreprocessor
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("train_final_model", PROJECT_ROOT / "logs" / "train_final_model.log")


def most_frequent_params(best_hp: dict, task: str, fset: str, model: str,
                         studies: list[str]) -> dict:
    """Return the most frequently selected hyperparameter values across folds."""
    votes: dict[str, dict] = {}
    for st in studies:
        key = f"{task}|{fset}|{model}|{st}"
        params = best_hp.get(key, {})
        for k, v in params.items():
            votes.setdefault(k, {})
            votes[k][str(v)] = votes[k].get(str(v), 0) + 1
    result = {}
    for k, val_counts in votes.items():
        best_val = max(val_counts.items(), key=lambda x: x[1])[0]
        if best_val == "None":
            result[k] = None
        elif best_val in ("true", "false"):
            result[k] = best_val == "true"
        else:
            try:
                result[k] = int(best_val)
            except ValueError:
                try:
                    result[k] = float(best_val)
                except ValueError:
                    result[k] = best_val
    return result


def main() -> None:
    cfg = load_config()
    seed = int(cfg["seed"])

    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    genus = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv", index_col=0)

    min_reads = int(cfg["qc"]["min_reads_per_sample"])
    keep_pos = np.flatnonzero(genus.sum(axis=1).to_numpy() >= min_reads)
    genus = genus.iloc[keep_pos].copy()
    meta = meta.set_index("sample_id", drop=False)
    meta = meta.loc[genus.index].copy()
    assert genus.index.equals(meta.index), "Index mismatch between genus and metadata"

    n_samples = len(meta)
    n_studies = meta["study_id"].nunique()
    studies = sorted(meta["study_id"].unique().tolist())
    LOGGER.info("Loaded %d samples from %d studies: %s", n_samples, n_studies, studies)

    min_prevalence_frac = float(cfg["features"]["min_prevalence_frac"])
    min_prevalence_studies = int(cfg["features"]["min_prevalence_studies"])
    clr_pseudocount = float(cfg["features"]["clr_pseudocount"])
    small_n_threshold = int(cfg["features"]["small_n_threshold"])
    small_n_max_genera = int(cfg["features"]["small_n_max_genera"])
    max_genera = small_n_max_genera if n_samples < small_n_threshold else None

    env_cols = ["latitude", "longitude", "is_rhizosphere"]
    meta["is_rhizosphere"] = (meta["rhizosphere_or_bulk"] == "rhizosphere").astype(float)

    prep = MicrobiomeEnvPreprocessor(
        feature_set="B",
        min_prevalence_frac=min_prevalence_frac,
        min_prevalence_studies=min_prevalence_studies,
        pseudocount=clr_pseudocount,
        max_genera=max_genera,
        center_clr_by_study=False,
        env_cols=[],
    )
    prep.fit(genus, meta)
    X = prep.transform(genus, meta)
    training_genera = prep.selected_genera_
    n_genera = len(training_genera)
    LOGGER.info("Selected %d genera for feature Set B", n_genera)

    clr_matrix = clr_transform(genus[training_genera], pseudocount=clr_pseudocount)

    y_cont = meta["pH"].to_numpy(dtype=float)

    q1, q2 = np.quantile(y_cont, [1.0 / 3.0, 2.0 / 3.0])
    ph_cutoffs = {"low_max": float(q1), "high_min": float(q2)}
    LOGGER.info("Pooled pH tertile cut-offs: low_max=%.4f, high_min=%.4f", q1, q2)

    y_class = np.digitize(y_cont, bins=[q1, q2], right=False)

    best_hp_path = PROJECT_ROOT / "results" / "tables" / "best_hyperparameters.json"
    best_hp = json.loads(best_hp_path.read_text(encoding="utf-8"))
    rf_params = most_frequent_params(best_hp, "classification", "B", "RandomForest", studies)
    LOGGER.info("Most frequent RF params across folds: %s", rf_params)
    if not rf_params:
        rf_params = {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 3}
        LOGGER.warning("No saved params found; using defaults: %s", rf_params)

    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        **rf_params,
    )
    model.fit(X, y_class)

    train_pred = model.predict(X)
    from sklearn.metrics import balanced_accuracy_score
    train_bal_acc = float(balanced_accuracy_score(y_class, train_pred))
    LOGGER.info("Training balanced accuracy (sanity check only, not a performance estimate): %.4f", train_bal_acc)

    study_arr = meta["study_id"].to_numpy()
    sample_ids = meta["sample_id"].to_numpy()
    n = len(sample_ids)
    cross_study_nn_dists = []
    for i in range(n):
        own_study = study_arr[i]
        other_mask = study_arr != own_study
        if not other_mask.any():
            continue
        diffs = clr_matrix.to_numpy()[other_mask] - clr_matrix.to_numpy()[i:i + 1]
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        cross_study_nn_dists.append(float(np.min(dists)))

    cross_study_nn_dists = np.array(cross_study_nn_dists)
    ood_threshold_90 = float(np.percentile(cross_study_nn_dists, 90))
    ood_median = float(np.median(cross_study_nn_dists))
    LOGGER.info("OOD threshold (90th pct of cross-study NN distances): %.4f", ood_threshold_90)
    LOGGER.info("OOD median distance: %.4f", ood_median)

    model_comparison = pd.read_csv(
        PROJECT_ROOT / "results" / "tables" / "model_comparison.csv"
    )
    micro_row = model_comparison[
        (model_comparison["task"] == "classification")
        & (model_comparison["feature_set"] == "B")
        & (model_comparison["model"] == "RandomForest")
    ]
    loso_bal_acc = float(micro_row["balanced_accuracy_mean"].iloc[0])
    loso_bal_acc_std = float(micro_row["balanced_accuracy_std"].iloc[0])
    loso_macro_f1 = float(micro_row["macro_f1_mean"].iloc[0])

    perm_path = PROJECT_ROOT / "results" / "tables" / "permutation_test.csv"
    perm_df = pd.read_csv(perm_path)
    perm_p = float(perm_df["p_value"].iloc[0])

    permanova_path = PROJECT_ROOT / "results" / "tables" / "permanova_results.csv"
    permanova_df = pd.read_csv(permanova_path)

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_dir / "final_rf_model.joblib")
    joblib.dump(prep, model_dir / "final_preprocessor.joblib")

    np.save(model_dir / "training_clr_matrix.npy", clr_matrix.to_numpy())
    pd.DataFrame({
        "sample_id": sample_ids,
        "study_id": study_arr,
    }).to_csv(model_dir / "training_sample_metadata.csv", index=False)

    import sklearn
    import scipy
    model_meta = {
        "model_type": "RandomForestClassifier",
        "feature_set": "B",
        "target": "pH_class",
        "target_definition": "Pooled pH tertiles (Low/Medium/High) — deployment differs from research LOSO which used per-fold tertiles",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "n_samples": n_samples,
        "n_studies": n_studies,
        "studies": studies,
        "n_genera": n_genera,
        "training_genera": training_genera,
        "hyperparameters": rf_params,
        "hyperparameter_source": "Most frequent values from results/tables/best_hyperparameters.json across 5 LOSO folds",
        "ph_cutoffs": ph_cutoffs,
        "ph_cutoffs_note": "Pooled tertiles on all 266 samples; research used per-fold tertiles inside LOSO",
        "ood_threshold_90": ood_threshold_90,
        "ood_median_distance": ood_median,
        "ood_method": "90th percentile of per-sample nearest-neighbour Aitchison distance to samples from a different study",
        "train_balanced_accuracy_sanity": train_bal_acc,
        "train_balanced_accuracy_note": "Training fit only — NOT a performance estimate",
        "loso_balanced_accuracy_mean": loso_bal_acc,
        "loso_balanced_accuracy_std": loso_bal_acc_std,
        "loso_macro_f1_mean": loso_macro_f1,
        "loso_source": "results/tables/model_comparison.csv",
        "permutation_p_value": perm_p,
        "permutation_source": "results/tables/permutation_test.csv",
        "permutation_note": "200 within-study label shuffles; p = 0.0647 not significant at alpha=0.05",
        "permanova": permanova_df.to_dict(orient="records"),
        "permanova_source": "results/tables/permanova_results.csv",
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "p6_note": "Preprocessing reuses src.features.MicrobiomeEnvPreprocessor and src.compositional.clr_transform from the research pipeline (read-only import).",
    }

    with open(model_dir / "model_meta.json", "w") as fh:
        json.dump(model_meta, fh, indent=2)

    with open(model_dir / "ph_cutoffs.json", "w") as fh:
        json.dump(ph_cutoffs, fh, indent=2)

    LOGGER.info("Saved model artifacts to %s", model_dir)
    print(f"Final model saved: {n_samples} samples, {n_studies} studies, {n_genera} genera")
    print(f"RF params: {rf_params}")
    print(f"LOSO balanced accuracy: {loso_bal_acc:.4f} +/- {loso_bal_acc_std:.4f}")
    print(f"Permutation p-value: {perm_p:.4f}")
    print(f"OOD threshold (90th pct): {ood_threshold_90:.4f}")


if __name__ == "__main__":
    main()