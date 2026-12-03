"""Phase 6: SHAP interpretation on held-out folds, top-20 genus stability, and per-study CLR centering sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.phase5_models import get_grid, load_aligned_data, make_model, run_nested_loso
from src.features import MicrobiomeEnvPreprocessor
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("phase6_interpret", PROJECT_ROOT / "logs" / "phase6_interpret.log")

KNOWN_PGPR_TRAITS = {
    "Bacillus": "PGPR: P-solubilization, IAA, siderophores, biocontrol",
    "Pseudomonas": "PGPR: P-solubilization, ACC deaminase, siderophores, biocontrol",
    "Flavobacterium": "Rhizosphere organic-matter turnover & plant growth promotion",
    "Massilia": "Rhizosphere colonization & P-solubilization",
    "Thermomonas": "Nitrogen cycling / denitrification in agricultural soils",
    "Rhizobium": "Biological nitrogen fixation (symbiotic/rhizospheric)",
    "Bradyrhizobium": "Biological nitrogen fixation in legume & cereal rotations",
    "Azospirillum": "Free-living nitrogen fixation & phytohormone production",
    "Streptomyces": "Antibiotic biocontrol & organic matter decomposition",
    "Sphingomonas": "Aromatic degradation & stress tolerance in rhizosphere",
    "Nitrospira": "Nitrite oxidation (nitrification)",
    "Gemmatimonas": "Soil carbon/phosphorus cycling",
    "Solirubrobacter": "Soil organic matter decomposition",
    "Nocardioides": "Xenobiotic & recalcitrant carbon degradation",
    "Lysobacter": "Antifungal lytic enzymes & biocontrol",
    "Paenibacillus": "Nitrogen fixation, P-solubilization, biocontrol",
    "Arthrobacter": "Nutrient cycling & abiotic stress tolerance",
}


def main() -> None:
    cfg = load_config()
    genus, meta = load_aligned_data(cfg)
    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    summary_df = pd.read_csv(tab_dir / "model_comparison.csv")

    reg_micro = summary_df[(summary_df["task"] == "regression") & (summary_df["feature_set"].isin(["B", "C"]))]
    best_reg = reg_micro.sort_values("rmse_mean", ascending=True).iloc[0]
    best_fset = str(best_reg["feature_set"])
    best_mdl = str(best_reg["model"])
    LOGGER.info("Computing held-out SHAP for Set %s + %s (regression on pH)", best_fset, best_mdl)

    best_hp_path = tab_dir / "best_hyperparameters.json"
    best_hp = json.loads(best_hp_path.read_text(encoding="utf-8")) if best_hp_path.exists() else {}

    logo = LeaveOneGroupOut()
    groups = meta["study_id"].to_numpy()
    y_cont = meta["pH"].to_numpy(dtype=float)
    env_cols = ["latitude", "longitude", "is_rhizosphere"]

    all_shap = []
    all_X_te = []
    top20_counts: dict[str, int] = {}
    n_folds = 0

    for tr_idx, te_idx in logo.split(genus, y_cont, groups=groups):
        n_folds += 1
        test_study = str(meta.iloc[te_idx]["study_id"].iloc[0])
        prep = MicrobiomeEnvPreprocessor(
            feature_set=best_fset,
            min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
            min_prevalence_studies=int(cfg["features"]["min_prevalence_studies"]),
            pseudocount=float(cfg["features"]["clr_pseudocount"]),
            env_cols=env_cols,
        )
        prep.fit(genus.iloc[tr_idx], meta.iloc[tr_idx])
        X_tr = prep.transform(genus.iloc[tr_idx], meta.iloc[tr_idx])
        X_te = prep.transform(genus.iloc[te_idx], meta.iloc[te_idx])

        params = best_hp.get(f"regression|{best_fset}|{best_mdl}|{test_study}", get_grid("regression", best_mdl)[0])
        mdl = make_model("regression", best_mdl, params, seed=42)
        mdl.fit(X_tr, y_cont[tr_idx])

        if best_mdl in ("RandomForest", "XGBoost"):
            explainer = shap.TreeExplainer(mdl)
            sv = explainer.shap_values(X_te)
        else:
            explainer = shap.LinearExplainer(mdl, X_tr)
            sv = explainer.shap_values(X_te)

        sv_df = pd.DataFrame(sv, index=X_te.index, columns=X_te.columns)
        genus_cols = [c for c in sv_df.columns if c.startswith("genus__")]
        fold_imp = sv_df[genus_cols].abs().mean(axis=0).sort_values(ascending=False)
        for feat in fold_imp.head(20).index:
            top20_counts[feat] = top20_counts.get(feat, 0) + 1
        all_shap.append(sv_df)
        all_X_te.append(X_te)

    shap_full = pd.concat(all_shap, axis=0).fillna(0.0)
    X_full = pd.concat(all_X_te, axis=0).fillna(0.0)
    genus_cols_all = [c for c in shap_full.columns if c.startswith("genus__")]

    mean_abs = shap_full[genus_cols_all].abs().mean(axis=0)
    top20 = mean_abs.sort_values(ascending=False).head(20)

    stab_rows = []
    for feat, imp in top20.items():
        gname = feat.replace("genus__", "")
        corr = float(np.corrcoef(X_full[feat].to_numpy(), shap_full[feat].to_numpy())[0, 1]) if X_full[feat].std() > 0 else 0.0
        direction = "Higher abundance -> Higher predicted pH" if corr >= 0 else "Higher abundance -> Lower predicted pH"
        stab_rows.append({
            "genus": gname,
            "mean_abs_shap": round(float(imp), 5),
            "direction": direction,
            "shap_feature_corr": round(corr, 3),
            "top20_fold_stability": round(top20_counts.get(feat, 0) / max(n_folds, 1), 3),
            "known_soil_role": KNOWN_PGPR_TRAITS.get(gname, "Soil/rhizosphere taxon (role not pre-annotated)"),
            "supporting_reference": "TO FILL BY STUDENT",
        })
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(tab_dir / "shap_top20_genera.csv", index=False)

    plt.figure(figsize=(9, 6))
    top_cols = list(top20.index)
    shap.summary_plot(
        shap_full[top_cols].to_numpy(),
        X_full[top_cols].rename(columns=lambda c: c.replace("genus__", "")),
        show=False,
        max_display=20,
    )
    plt.title(f"Held-Out SHAP Summary (Set {best_fset} + {best_mdl}, pH Regression)")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_summary_top20.png", dpi=200)
    plt.close()

    sens_path = tab_dir / "sensitivity_centered_clr_setC.csv"
    if not sens_path.exists():
        sens_sum, _, _ = run_nested_loso(genus, meta, cfg, center_clr_by_study=True)
        sens_c = sens_sum[sens_sum["feature_set"] == "C"].copy()
        sens_c.to_csv(sens_path, index=False)
    LOGGER.info("Phase 6 interpretation & sensitivity analysis complete.")


if __name__ == "__main__":
    main()
