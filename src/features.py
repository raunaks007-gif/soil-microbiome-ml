"""Leakage-safe feature engineering and preprocessing fitted strictly on training folds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.compositional import clr_transform


FORBIDDEN_TARGET_COLS = {"pH", "SOC", "soil_health_class", "target", "target_class"}


@dataclass
class MicrobiomeEnvPreprocessor:
    """Fit prevalence filtering, CLR, imputation, and scaling on training data only."""

    feature_set: str = "C"  # "A" = env only, "B" = microbiome only, "C" = both
    min_prevalence_frac: float = 0.10
    min_prevalence_studies: int = 2
    pseudocount: float = 0.5
    max_genera: int | None = None
    center_clr_by_study: bool = False
    env_cols: list[str] = field(default_factory=list)
    selected_genera_: list[str] = field(default_factory=list)
    env_medians_: dict[str, float] = field(default_factory=dict)
    env_missing_indicator_cols_: list[str] = field(default_factory=list)
    scaler_: StandardScaler | None = None
    study_clr_means_: dict[str, np.ndarray] = field(default_factory=dict)
    global_clr_mean_: np.ndarray | None = None
    feature_names_: list[str] = field(default_factory=list)

    def fit(
        self,
        genus_train: pd.DataFrame,
        meta_train: pd.DataFrame,
        study_col: str = "study_id",
    ) -> "MicrobiomeEnvPreprocessor":
        """Fit all preprocessing parameters strictly on training samples."""
        if any(c in FORBIDDEN_TARGET_COLS for c in self.env_cols):
            raise ValueError(f"Label leakage detected in env_cols: {self.env_cols}")

        n_samples = len(genus_train)
        if self.feature_set in ("B", "C"):
            # Prevalence filter per study (excluding Unclassified if desired? Keep all harmonized genera)
            studies = meta_train[study_col].values
            unique_studies = np.unique(studies)
            req_studies = min(self.min_prevalence_studies, len(unique_studies))
            present = (genus_train.to_numpy() > 0).astype(int)
            study_pass_counts = np.zeros(genus_train.shape[1], dtype=int)
            for st in unique_studies:
                mask = studies == st
                frac = present[mask].mean(axis=0)
                study_pass_counts += (frac >= self.min_prevalence_frac).astype(int)
            keep_mask = study_pass_counts >= req_studies
            kept = genus_train.columns[keep_mask].tolist()
            if not kept:
                # Fallback if strict threshold removes all: top prevalent overall
                overall_prev = present.mean(axis=0)
                kept = genus_train.columns[overall_prev >= self.min_prevalence_frac].tolist()

            if self.max_genera is not None and len(kept) > self.max_genera:
                overall_prev = (genus_train[kept].to_numpy() > 0).mean(axis=0)
                top_idx = np.argsort(overall_prev)[::-1][: self.max_genera]
                kept = [kept[i] for i in top_idx]

            self.selected_genera_ = kept
            clr_tr = clr_transform(genus_train[self.selected_genera_], pseudocount=self.pseudocount)
            if self.center_clr_by_study:
                self.study_clr_means_ = {}
                for st in unique_studies:
                    mask = studies == st
                    self.study_clr_means_[str(st)] = clr_tr.iloc[mask].mean(axis=0).to_numpy()
                self.global_clr_mean_ = clr_tr.mean(axis=0).to_numpy()

        if self.feature_set in ("A", "C") and self.env_cols:
            self.env_medians_ = {}
            self.env_missing_indicator_cols_ = []
            for col in self.env_cols:
                vals = pd.to_numeric(meta_train[col], errors="coerce")
                med = float(vals.median()) if vals.notna().any() else 0.0
                self.env_medians_[col] = med
                if vals.isna().any():
                    self.env_missing_indicator_cols_.append(f"{col}_isna")

        X_tr = self._build_matrix(genus_train, meta_train, study_col=study_col)
        self.feature_names_ = list(X_tr.columns)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(X_tr.to_numpy(dtype=float))
        return self

    def _build_matrix(
        self,
        genus_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        study_col: str = "study_id",
    ) -> pd.DataFrame:
        parts = []
        if self.feature_set in ("B", "C"):
            clr_df = clr_transform(genus_df[self.selected_genera_], pseudocount=self.pseudocount)
            if self.center_clr_by_study:
                arr = clr_df.to_numpy(dtype=float).copy()
                studies = meta_df[study_col].astype(str).values
                for i, st in enumerate(studies):
                    # For unseen test studies, center by test study's own unlabeled feature mean (per Phase 6 optional note)
                    # or training study mean if seen during fit
                    if st in self.study_clr_means_:
                        arr[i] -= self.study_clr_means_[st]
                    else:
                        mask = studies == st
                        arr[i] -= arr[mask].mean(axis=0) if mask.sum() > 1 else self.global_clr_mean_
                clr_df = pd.DataFrame(arr, index=clr_df.index, columns=clr_df.columns)
            clr_df = clr_df.add_prefix("genus__")
            parts.append(clr_df)

        if self.feature_set in ("A", "C") and self.env_cols:
            env_df = pd.DataFrame(index=genus_df.index)
            for col in self.env_cols:
                vals = pd.Series(pd.to_numeric(meta_df[col], errors="coerce").to_numpy(), index=genus_df.index)
                if f"{col}_isna" in self.env_missing_indicator_cols_:
                    env_df[f"env__{col}_isna"] = vals.isna().astype(float)
                env_df[f"env__{col}"] = vals.fillna(self.env_medians_[col]).astype(float)
            parts.append(env_df)

        if not parts:
            raise ValueError(f"Empty feature matrix for feature_set={self.feature_set}")
        out = pd.concat(parts, axis=1)
        if out.isna().any().any():
            raise ValueError("Feature matrix contains NaN after preprocessing")
        return out

    def transform(
        self,
        genus_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        study_col: str = "study_id",
    ) -> pd.DataFrame:
        """Transform data using parameters fitted on training fold."""
        if self.scaler_ is None:
            raise RuntimeError("Preprocessor must be fitted before calling transform.")
        X = self._build_matrix(genus_df, meta_df, study_col=study_col)
        scaled = self.scaler_.transform(X[self.feature_names_].to_numpy(dtype=float))
        return pd.DataFrame(scaled, index=X.index, columns=self.feature_names_)
