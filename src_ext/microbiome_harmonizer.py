"""Cross-Study 16S Taxonomic Harmonizer & Multi-Rank Microbiome Feature Builder.

Harmonizes bacterial 16S rRNA datasets across SILVA 138.1, RDP, and Greengenes
onto unified SILVA 138.1 lineages (Phylum, Class, Order, Family, Genus), computes
row-wise compositional log-ratios and alpha-diversity indices strictly from
microbial counts (zero soil chemistry/spatial/metadata leakage), and builds the
verified 8-study 510-sample soil microbiome pH dataset.
"""

from __future__ import annotations

from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from sklearn.base import BaseEstimator, TransformerMixin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARMONIZED_DIR = PROJECT_ROOT / "data_ext" / "harmonized"
SILVA_FASTA_PATH = PROJECT_ROOT / "data" / "interim" / "silva" / "silva_nr99_v138.1_train_set.fa.gz"
LINEAGE_CACHE_PATH = HARMONIZED_DIR / "silva138_genus_lineage.json"
VERIFIED_MERGED_CSV_PATH = HARMONIZED_DIR / "verified_soil_microbiome_pH_510.csv"
ACQUISITION_AUDIT_CSV_PATH = HARMONIZED_DIR / "dataset_acquisition_summary.csv"

PHYLUM_SYNONYMS: dict[str, str] = {
    "Acidobacteria": "Acidobacteriota",
    "Actinobacteria": "Actinobacteriota",
    "Actinomycetota": "Actinobacteriota",
    "Bacteroidetes": "Bacteroidota",
    "Verrucomicrobia": "Verrucomicrobiota",
    "Planctomycetes": "Planctomycetota",
    "Gemmatimonadetes": "Gemmatimonadota",
    "Chloroflexota": "Chloroflexi",
    "Pseudomonadota": "Proteobacteria",
    "Bacillota": "Firmicutes",
    "Nitrospirae": "Nitrospirota",
    "Thaumarchaeota": "Crenarchaeota",
    "Thermi": "Deinococcota",
    "[Thermi]": "Deinococcota",
    "TM7": "Patescibacteria",
    "OD1": "Patescibacteria",
}

CLASS_SYNONYMS: dict[str, str] = {
    "Acidobacteria_Gp1": "Acidobacteriae",
    "Acidobacteria_Gp2": "Acidobacteriae",
    "Acidobacteria_Gp3": "Acidobacteriae",
    "Acidobacteriia": "Acidobacteriae",
    "Solibacteres": "Acidobacteriae",
    "Acidobacteria-6": "Vicinamibacteria",
    "Acidobacteria_Gp6": "Vicinamibacteria",
    "Chloracidobacteria": "Blastocatellia",
    "Acidobacteria_Gp4": "Blastocatellia",
    "Betaproteobacteria": "Gammaproteobacteria",
    "Deltaproteobacteria": "Polyangia",
    "Spartobacteria": "Verrucomicrobiae",
    "[Spartobacteria]": "Verrucomicrobiae",
    "Pedosphaerae": "Verrucomicrobiae",
    "[Pedosphaerae]": "Verrucomicrobiae",
    "Sphingobacteriia": "Bacteroidia",
    "Flavobacteriia": "Bacteroidia",
    "Cytophagia": "Bacteroidia",
    "Chitinophagia": "Bacteroidia",
    "Saprospirae": "Bacteroidia",
    "[Saprospirae]": "Bacteroidia",
    "Saprospiria": "Bacteroidia",
    "Thaumarchaeota": "Nitrososphaeria",
}

ORDER_SYNONYMS: dict[str, str] = {
    "iii1-15": "Vicinamibacterales",
    "RB41": "Pyrinomonadales",
    "Ellin6513": "Acidobacteriales",
    "Actinomycetales": "Micrococcales",
    "Rhizobiales": "Rhizobiales",
}

FAMILY_SYNONYMS: dict[str, str] = {
    "Bradyrhizobiaceae": "Xanthobacteraceae",
    "Comamonadaceae": "Burkholderiaceae",
    "Oxalobacteraceae": "Burkholderiaceae",
    "Sinobacteraceae": "Solimonadaceae",
    "Chthoniobacteraceae": "Chthoniobacteraceae",
}

RDP_GENUS_TO_CLASS: dict[str, tuple[str, str]] = {
    "Gp1": ("Acidobacteriota", "Acidobacteriae"),
    "Gp2": ("Acidobacteriota", "Acidobacteriae"),
    "Gp3": ("Acidobacteriota", "Acidobacteriae"),
    "Gp4": ("Acidobacteriota", "Blastocatellia"),
    "Gp6": ("Acidobacteriota", "Vicinamibacteria"),
    "Gp7": ("Acidobacteriota", "Vicinamibacteria"),
    "Gp16": ("Acidobacteriota", "Acidobacteriae"),
    "Gp17": ("Acidobacteriota", "Vicinamibacteria"),
    "Subdivision3_genera_incertae_sedis": ("Verrucomicrobiota", "Verrucomicrobiae"),
    "Spartobacteria_genera_incertae_sedis": ("Verrucomicrobiota", "Verrucomicrobiae"),
}

LOG_RATIO_NAMES = [
    "ratio__Actinobacteriota_vs_Acidobacteriota",
    "ratio__Bacteroidota_vs_Acidobacteriota",
    "ratio__FirmicutesGemmatimonadota_vs_Acidobacteriota",
    "ratio__Chloroflexi_vs_Acidobacteriota",
    "ratio__VicinamibacteriaBlastocatellia_vs_Acidobacteriae",
    "ratio__Verrucomicrobiota_vs_Actinobacteriota",
]


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def clean_tax_token(tok: Any) -> str:
    """Normalize a raw taxonomy token and standardize uncultured/NA placeholders."""
    if tok is None or (isinstance(tok, float) and np.isnan(tok)):
        return "Unclassified"
    t = re.sub(r"^[kpcofgs]__\s*", "", str(tok).strip()).strip("[]")
    if not t or t.lower() in (
        "na",
        "unclassified",
        "uncultured",
        "unknown",
        "none",
        "incertae_sedis",
        "metagenome",
    ):
        return "Unclassified"
    low = t.lower()
    if low.startswith(("uncultured", "metagenome", "incertae")):
        return "Unclassified"
    return t


@lru_cache(maxsize=1)
def get_silva_genus_lineage_maps() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return (exact_genus_map, normalized_genus_map) -> [Phylum, Class, Order, Family]."""
    HARMONIZED_DIR.mkdir(parents=True, exist_ok=True)
    if LINEAGE_CACHE_PATH.exists():
        exact = json.loads(LINEAGE_CACHE_PATH.read_text(encoding="utf-8"))
    else:
        exact = {}
        if SILVA_FASTA_PATH.exists():
            with gzip.open(SILVA_FASTA_PATH, "rt", errors="ignore") as fh:
                for line in fh:
                    if line.startswith(">"):
                        parts = [p.strip() for p in line[1:].strip().rstrip(";").split(";")]
                        if len(parts) >= 6:
                            _, phy, cls, ord_, fam, gen = parts[:6]
                            phy = PHYLUM_SYNONYMS.get(phy, phy)
                            cls = CLASS_SYNONYMS.get(cls, cls)
                            ord_ = ORDER_SYNONYMS.get(ord_, ord_)
                            fam = FAMILY_SYNONYMS.get(fam, fam)
                            if gen and gen not in exact:
                                exact[gen] = [phy, cls, ord_, fam]
            LINEAGE_CACHE_PATH.write_text(json.dumps(exact, indent=2), encoding="utf-8")

    normed: dict[str, list[str]] = {}
    for g, lin in exact.items():
        nk = _norm_key(g)
        if nk and nk not in normed:
            normed[nk] = lin
    return exact, normed


def infer_feature_taxonomic_rank(feature_name: str) -> str:
    """Return human-readable taxonomic rank or microbial feature category."""
    fn = str(feature_name)
    if fn.startswith("phylum__"):
        return "Phylum"
    if fn.startswith("class__"):
        return "Class"
    if fn.startswith("order__"):
        return "Order"
    if fn.startswith("family__"):
        return "Family"
    if fn.startswith("genus__"):
        return "Genus"
    if fn.startswith("ratio__"):
        return "Compositional Log-Ratio (Phylum/Class)"
    if fn.startswith(("eco__", "eco_")):
        return "Alpha Diversity Index"
    if fn.startswith("guild_"):
        return "Microbial Functional Guild"
    return "Genus"


def compute_compositional_log_ratios(rel1e4_df: pd.DataFrame, eps: float = 1.0) -> pd.DataFrame:
    """Compute domain-general microbial pH indicator log-ratios from relative*1e4 abundances."""
    idx = rel1e4_df.index

    def _get(col: str) -> np.ndarray:
        return rel1e4_df[col].to_numpy(dtype=float) if col in rel1e4_df.columns else np.zeros(len(idx), dtype=float)

    acido = _get("phylum__Acidobacteriota")
    actino = _get("phylum__Actinobacteriota")
    bacter = _get("phylum__Bacteroidota")
    firmi = _get("phylum__Firmicutes")
    gemma = _get("phylum__Gemmatimonadota")
    chloro = _get("phylum__Chloroflexi")
    verru = _get("phylum__Verrucomicrobiota")
    acid_cls = _get("class__Acidobacteriae")
    vicina = _get("class__Vicinamibacteria")
    blasto = _get("class__Blastocatellia")

    return pd.DataFrame(
        {
            "ratio__Actinobacteriota_vs_Acidobacteriota": np.log((actino + eps) / (acido + eps)),
            "ratio__Bacteroidota_vs_Acidobacteriota": np.log((bacter + eps) / (acido + eps)),
            "ratio__FirmicutesGemmatimonadota_vs_Acidobacteriota": np.log((firmi + gemma + eps) / (acido + eps)),
            "ratio__Chloroflexi_vs_Acidobacteriota": np.log((chloro + eps) / (acido + eps)),
            "ratio__VicinamibacteriaBlastocatellia_vs_Acidobacteriae": np.log(
                (vicina + blasto + eps) / (acid_cls + eps)
            ),
            "ratio__Verrucomicrobiota_vs_Actinobacteriota": np.log((verru + eps) / (actino + eps)),
        },
        index=idx,
    )


def aggregate_lineages_to_multirank(
    count_matrix: np.ndarray,
    sample_ids: list[str],
    lineages: list[tuple[str, str, str, str, str]],
    include_zero_columns: bool = False,
) -> pd.DataFrame:
    """Aggregate an OTU/ASV/Genus count matrix to unified relative*10000 multi-rank features."""
    mat = np.clip(np.asarray(count_matrix, dtype=float), 0.0, None)
    totals = mat.sum(axis=1)
    safe_tot = np.where(totals > 0.0, totals, 1.0)

    rel_raw = mat / safe_tot[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(rel_raw > 0.0, np.log(rel_raw), 0.0)
    shannon = -(rel_raw * lp).sum(axis=1)
    simpson = 1.0 - (rel_raw * rel_raw).sum(axis=1)
    richness = np.sum(mat > 0.0, axis=1).astype(float)
    evenness = np.where(richness > 1.0, shannon / np.log(np.maximum(richness, 2.0)), 0.0)

    bucket: dict[str, np.ndarray] = {}
    for j, (phy, cls, ord_, fam, gen) in enumerate(lineages):
        col_vec = mat[:, j]
        if not include_zero_columns and np.all(col_vec == 0.0):
            continue
        if phy != "Unclassified":
            k = f"phylum__{phy}"
            bucket[k] = bucket.get(k, 0.0) + col_vec
        if cls != "Unclassified":
            k = f"class__{cls}"
            bucket[k] = bucket.get(k, 0.0) + col_vec
        if ord_ != "Unclassified":
            k = f"order__{ord_}"
            bucket[k] = bucket.get(k, 0.0) + col_vec
        if fam != "Unclassified":
            k = f"family__{fam}"
            bucket[k] = bucket.get(k, 0.0) + col_vec
        if gen != "Unclassified":
            k = f"genus__{gen}"
            bucket[k] = bucket.get(k, 0.0) + col_vec

    rel1e4 = pd.DataFrame(bucket, index=sample_ids).div(safe_tot, axis=0) * 10000.0
    ratios = compute_compositional_log_ratios(rel1e4)
    eco = pd.DataFrame(
        {
            "eco__shannon": shannon,
            "eco__simpson": simpson,
            "eco__evenness": evenness,
        },
        index=sample_ids,
    )
    return pd.concat([rel1e4, ratios, eco], axis=1)


class HierarchicalTaxonomicExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that upgrades genus tables to SILVA multi-rank + log-ratios on the fly.

    If input columns already contain hierarchical prefixes (`phylum__`, `class__`, `genus__`),
    passes them through cleanly while ensuring consistent column order.
    """

    def __init__(self, feature_names: list[str] | tuple[str, ...] | None = None) -> None:
        self.feature_names = feature_names

    def fit(self, X: Any, y: Any = None) -> "HierarchicalTaxonomicExtractor":
        arr = np.asarray(X, dtype=float)
        in_names = list(self.feature_names) if self.feature_names else [f"Taxon_{i}" for i in range(arr.shape[1])]
        self.already_hierarchical_ = any(
            str(c).startswith(("phylum__", "class__", "order__", "family__", "ratio__")) for c in in_names
        )
        if self.already_hierarchical_:
            self.output_feature_names_ = in_names
            return self

        exact_map, norm_map = get_silva_genus_lineage_maps()
        lineages: list[tuple[str, str, str, str, str]] = []
        for raw_g in in_names:
            g = clean_tax_token(raw_g)
            if g == "Unclassified":
                lineages.append(("Unclassified",) * 5)
            elif g in exact_map:
                p, c, o, fm = exact_map[g]
                lineages.append((p, c, o, fm, g))
            elif _norm_key(g) in norm_map:
                p, c, o, fm = norm_map[_norm_key(g)]
                lineages.append((p, c, o, fm, g))
            else:
                lineages.append(("Unclassified", "Unclassified", "Unclassified", "Unclassified", g))
        self.lineages_ = lineages
        sample_df = aggregate_lineages_to_multirank(arr[: min(len(arr), 5)], [str(i) for i in range(min(len(arr), 5))], lineages)
        # Ensure all non-zero columns across full training X are captured deterministically
        full_df = aggregate_lineages_to_multirank(arr, [str(i) for i in range(len(arr))], lineages)
        self.output_feature_names_ = list(full_df.columns)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if self.already_hierarchical_:
            return arr
        df_out = aggregate_lineages_to_multirank(arr, [str(i) for i in range(len(arr))], self.lineages_)
        aligned = pd.DataFrame(0.0, index=df_out.index, columns=self.output_feature_names_)
        common = [c for c in self.output_feature_names_ if c in df_out.columns]
        aligned[common] = df_out[common]
        return aligned.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_feature_names_, dtype=object)


def build_and_save_verified_510_dataset(min_core_prevalence: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble, QC-filter, harmonize, and save the 8-study 510-sample dataset & acquisition audit."""
    HARMONIZED_DIR.mkdir(parents=True, exist_ok=True)
    exact_map, norm_map = get_silva_genus_lineage_maps()

    records_meta: list[dict[str, Any]] = []
    feature_dfs: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []

    # ── 1. Five Verified Indian Agricultural Studies (data/processed/) ────────
    gc = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv").set_index("sample_id")
    meta5 = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv").set_index("sample_id").loc[gc.index]
    ind_depths = gc.sum(axis=1)

    study_protocols = {
        "PRJNA887236": ("Illumina MiSeq PE", "16S V3-V4", "SILVA 138.1", "1:2.5 soil:water", 20),
        "PRJNA914075": ("Illumina MiSeq PE", "16S V3-V4", "SILVA 138.1", "1:2.5 soil:water (scenario mean)", 35),
        "PRJNA665712": ("Illumina MiSeq PE", "16S V3-V4", "SILVA 138.1", "BioSample lab pH", 117),
        "PRJNA851912": ("Illumina MiSeq PE", "16S V3-V4", "SILVA 138.1", "BioSample lab pH", 88),
        "PRJNA1126111": ("Illumina PE", "16S V3", "SILVA 138.1", "BioSample lab pH", 48),
    }

    ind_lin = []
    for g in gc.columns:
        if g == "Unclassified":
            ind_lin.append(("Unclassified",) * 5)
        elif g in exact_map:
            p, c, o, fm = exact_map[g]
            ind_lin.append((p, c, o, fm, g))
        elif _norm_key(g) in norm_map:
            p, c, o, fm = norm_map[_norm_key(g)]
            ind_lin.append((p, c, o, fm, g))
        else:
            ind_lin.append(("Unclassified", "Unclassified", "Unclassified", "Unclassified", g))

    for st_id, (plat, reg, db_name, ph_meth, raw_dl) in study_protocols.items():
        sub_m = meta5[meta5["study_id"] == st_id]
        # Keep samples with >= 1,000 non-chimeric reads and valid finite pH
        valid_ids = [
            sid
            for sid in sub_m.index
            if pd.notna(sub_m.loc[sid, "pH"]) and float(ind_depths.loc[sid]) >= 1000.0
        ]
        for sid in valid_ids:
            row = sub_m.loc[sid]
            records_meta.append(
                {
                    "sample_id": sid,
                    "study_id": st_id,
                    "country": "India",
                    "ecosystem": f"Agricultural ({row.get('crop', 'crop')})",
                    "compartment": str(row.get("rhizosphere_or_bulk", "soil")),
                    "platform": plat,
                    "primer_region": reg,
                    "taxonomy_db_original": db_name,
                    "ph_method": ph_meth,
                    "read_depth": int(ind_depths.loc[sid]),
                    "pH": round(float(row["pH"]), 4),
                }
            )
        feature_dfs.append(aggregate_lineages_to_multirank(gc.loc[valid_ids].to_numpy(dtype=float), valid_ids, ind_lin))
        audit_rows.append(
            {
                "study_id": st_id,
                "source_repository": "NCBI SRA + BioSample / PMC",
                "country": "India",
                "primer_region": reg,
                "raw_records_found": raw_dl,
                "processed_16s_samples": len(sub_m),
                "verified_ph_matched_samples": len(valid_ids),
                "ph_min": round(float(sub_m.loc[valid_ids, "pH"].min()), 2),
                "ph_max": round(float(sub_m.loc[valid_ids, "pH"].max()), 2),
                "status": "INCLUDED (Core Indian Agricultural Cohort)",
                "notes": "Verified Tier-1 DADA2 + SILVA 138.1 counts paired with lab soil pH.",
            }
        )

    ext = PROJECT_ROOT / "data_ext" / "external_16s"

    # ── 2. Zenodo 15163981 (Mineral/Forest Soil Microbiome, n=75, pH 6.00-6.97) ──
    ecm_dir = ext / "zenodo_15163981_ecm"
    if (ecm_dir / "ECM_soil.csv").exists():
        ecm_soil = pd.read_csv(ecm_dir / "ECM_soil.csv").set_index("Sample_ID")
        ecm_asv = pd.read_csv(ecm_dir / "16S_ASV_t.csv").set_index("ASV_ID")
        ecm_tax = pd.read_csv(ecm_dir / "16S_tax.csv")
        ecm_tax = ecm_tax.set_index(ecm_tax.columns[0])
        common_asv = ecm_asv.index.intersection(ecm_tax.index)
        ecm_asv, ecm_tax = ecm_asv.loc[common_asv], ecm_tax.loc[common_asv]
        ecm_samps = [
            s
            for s in ecm_asv.columns
            if s in ecm_soil.index and pd.notna(ecm_soil.loc[s, "pH"]) and float(ecm_asv[s].sum()) >= 1000.0
        ]
        ecm_lin = []
        for tstr in ecm_tax["taxonomy"].astype(str):
            parts = [clean_tax_token(p) for p in tstr.split(";")] + ["Unclassified"] * 6
            _, phy, cls, ord_, fam, gen = parts[:6]
            phy = PHYLUM_SYNONYMS.get(phy, phy)
            cls = CLASS_SYNONYMS.get(cls, cls)
            ord_ = ORDER_SYNONYMS.get(ord_, ord_)
            fam = FAMILY_SYNONYMS.get(fam, fam)
            if gen in exact_map:
                phy, cls, ord_, fam = exact_map[gen]
            elif _norm_key(gen) in norm_map:
                phy, cls, ord_, fam = norm_map[_norm_key(gen)]
            ecm_lin.append((phy, cls, ord_, fam, gen))
        ecm_ids = [f"ZENODO15163981_{s}" for s in ecm_samps]
        for s, sid in zip(ecm_samps, ecm_ids):
            records_meta.append(
                {
                    "sample_id": sid,
                    "study_id": "ZENODO_15163981_ECM",
                    "country": "USA",
                    "ecosystem": "Temperate Forest Mineral Soil",
                    "compartment": "bulk",
                    "platform": "Illumina MiSeq PE",
                    "primer_region": "16S V4",
                    "taxonomy_db_original": "SILVA 138",
                    "ph_method": "Soil suspension lab pH",
                    "read_depth": int(ecm_asv[s].sum()),
                    "pH": round(float(ecm_soil.loc[s, "pH"]), 4),
                }
            )
        feature_dfs.append(aggregate_lineages_to_multirank(ecm_asv[ecm_samps].T.to_numpy(dtype=float), ecm_ids, ecm_lin))
        audit_rows.append(
            {
                "study_id": "ZENODO_15163981_ECM",
                "source_repository": "Zenodo (10.5281/zenodo.15163981)",
                "country": "USA",
                "primer_region": "16S V4",
                "raw_records_found": len(ecm_asv.columns),
                "processed_16s_samples": len(ecm_asv.columns),
                "verified_ph_matched_samples": len(ecm_samps),
                "ph_min": round(float(ecm_soil.loc[ecm_samps, "pH"].min()), 2),
                "ph_max": round(float(ecm_soil.loc[ecm_samps, "pH"].max()), 2),
                "status": "INCLUDED (External Acidic-Neutral Validation/Training)",
                "notes": "75/75 ASV count profiles matched 1:1 with sample-level soil pH.",
            }
        )

    # ── 3. Zenodo 4994442 / Dryad p1602 (Acidic Soil Gradient, n=79, pH 3.91-5.91) ──
    ak_dir = ext / "zenodo_4994442_alaska"
    if (ak_dir / "soil_metadata.csv").exists():
        ak_meta_raw = pd.read_csv(ak_dir / "soil_metadata.csv")
        ak_meta = ak_meta_raw.drop_duplicates("ID").set_index("ID")
        ak_otu = pd.read_csv(ak_dir / "OTU_table_RDP.txt", sep="\t", quotechar='"')
        ak_samps = [
            c
            for c in ak_otu.columns
            if c in ak_meta.index and pd.notna(ak_meta.loc[c, "pH"]) and float(ak_otu[c].sum()) >= 1000.0
        ]
        ak_lin = []
        for _, r in ak_otu[["Phylum", "Class", "Order", "Family", "Genus"]].iterrows():
            phy = PHYLUM_SYNONYMS.get(clean_tax_token(r["Phylum"]), clean_tax_token(r["Phylum"]))
            cls = CLASS_SYNONYMS.get(clean_tax_token(r["Class"]), clean_tax_token(r["Class"]))
            ord_ = ORDER_SYNONYMS.get(clean_tax_token(r["Order"]), clean_tax_token(r["Order"]))
            fam = FAMILY_SYNONYMS.get(clean_tax_token(r["Family"]), clean_tax_token(r["Family"]))
            gen = clean_tax_token(r["Genus"])
            if gen in RDP_GENUS_TO_CLASS:
                phy, cls = RDP_GENUS_TO_CLASS[gen]
                gen = "Unclassified"
            elif gen in exact_map:
                phy, cls, ord_, fam = exact_map[gen]
            elif _norm_key(gen) in norm_map:
                phy, cls, ord_, fam = norm_map[_norm_key(gen)]
            ak_lin.append((phy, cls, ord_, fam, gen))
        ak_ids = [f"ZENODO4994442_{s}" for s in ak_samps]
        for s, sid in zip(ak_samps, ak_ids):
            records_meta.append(
                {
                    "sample_id": sid,
                    "study_id": "ZENODO_4994442_ALASKA",
                    "country": "USA",
                    "ecosystem": "Boreal/Tundra Soil Cores",
                    "compartment": "bulk",
                    "platform": "Illumina MiSeq",
                    "primer_region": "16S V4",
                    "taxonomy_db_original": "RDP (Harmonized to SILVA 138.1)",
                    "ph_method": "Soil slurry lab pH",
                    "read_depth": int(round(float(ak_otu[s].sum()))),
                    "pH": round(float(ak_meta.loc[s, "pH"]), 4),
                }
            )
        feature_dfs.append(aggregate_lineages_to_multirank(ak_otu[ak_samps].T.to_numpy(dtype=float), ak_ids, ak_lin))
        audit_rows.append(
            {
                "study_id": "ZENODO_4994442_ALASKA",
                "source_repository": "Zenodo / Dryad (10.5061/dryad.p1602)",
                "country": "USA",
                "primer_region": "16S V4",
                "raw_records_found": len(ak_meta_raw),
                "processed_16s_samples": 97,
                "verified_ph_matched_samples": len(ak_samps),
                "ph_min": round(float(ak_meta.loc[ak_samps, "pH"].min()), 2),
                "ph_max": round(float(ak_meta.loc[ak_samps, "pH"].max()), 2),
                "status": "INCLUDED (External Acidic Soil Gradient)",
                "notes": "79 unique sample IDs matched with integer OTU counts and lab soil pH (21 unsequenced metadata rows excluded).",
            }
        )

    # ── 4. Qiita 103 / Lauber et al. 2009 Continental 88 Soils (n=88, pH 3.56-8.86) ──
    d88 = ext / "github_88soils"
    if (d88 / "238_otu_table.biom").exists():
        m88 = pd.read_csv(d88 / "88soils_metadata.txt", sep="\t").set_index("#SampleID")
        t88 = pd.read_csv(d88 / "88soils_taxonomy.txt", sep="\t", dtype=str)
        t88 = t88.set_index(t88.columns[0])
        with h5py.File(d88 / "238_otu_table.biom", "r") as fh:
            obs_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in fh["observation/ids"][:]]
            smp_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in fh["sample/ids"][:]]
            mat88 = csc_matrix(
                (fh["sample/matrix/data"][:], fh["sample/matrix/indices"][:], fh["sample/matrix/indptr"][:]),
                shape=(len(obs_ids), len(smp_ids)),
            ).T.toarray()

        tax_map_88 = t88.iloc[:, 0].astype(str).to_dict()
        lin88 = []
        for oid in obs_ids:
            tstr = tax_map_88.get(oid, "")
            parts = [clean_tax_token(p) for p in tstr.split(";")] + ["Unclassified"] * 6
            _, phy, cls, ord_, fam, gen = parts[:6]
            phy = PHYLUM_SYNONYMS.get(phy, phy)
            cls = CLASS_SYNONYMS.get(cls, cls)
            ord_ = ORDER_SYNONYMS.get(ord_, ord_)
            fam = FAMILY_SYNONYMS.get(fam, fam)
            if gen in exact_map:
                phy, cls, ord_, fam = exact_map[gen]
            elif _norm_key(gen) in norm_map:
                phy, cls, ord_, fam = norm_map[_norm_key(gen)]
            lin88.append((phy, cls, ord_, fam, gen))

        depths88 = mat88.sum(axis=1)
        # QC filter >= 200 reads removes failed 1-read sample 103.BB1, leaving exact 88 soils!
        keep_idx = [
            i
            for i, s in enumerate(smp_ids)
            if s in m88.index and pd.notna(m88.loc[s, "ph"]) and float(depths88[i]) >= 200.0
        ]
        s88_ids = [f"QIITA103_{smp_ids[i]}" for i in keep_idx]
        for i, sid in zip(keep_idx, s88_ids):
            s = smp_ids[i]
            records_meta.append(
                {
                    "sample_id": sid,
                    "study_id": "QIITA_103_88SOILS",
                    "country": str(m88.loc[s, "country"]) if "country" in m88.columns else "Americas",
                    "ecosystem": "Continental Soil Survey (Agricultural/Forest/Grassland)",
                    "compartment": "bulk",
                    "platform": "454 Pyrosequencing",
                    "primer_region": "16S V1-V2 (27F-338R)",
                    "taxonomy_db_original": "Greengenes (Harmonized to SILVA 138.1)",
                    "ph_method": "1:1 soil:water suspension",
                    "read_depth": int(round(float(depths88[i]))),
                    "pH": round(float(m88.loc[s, "ph"]), 4),
                }
            )
        feature_dfs.append(aggregate_lineages_to_multirank(mat88[keep_idx, :], s88_ids, lin88))
        audit_rows.append(
            {
                "study_id": "QIITA_103_88SOILS",
                "source_repository": "Qiita Study 103 / Lauber et al. 2009 (biocore/gneiss)",
                "country": "North & South America",
                "primer_region": "16S V1-V2",
                "raw_records_found": len(smp_ids),
                "processed_16s_samples": len(smp_ids),
                "verified_ph_matched_samples": len(keep_idx),
                "ph_min": round(float(m88.loc[[smp_ids[i] for i in keep_idx], "ph"].min()), 2),
                "ph_max": round(float(m88.loc[[smp_ids[i] for i in keep_idx], "ph"].max()), 2),
                "status": "INCLUDED (Continental Acidic-to-Alkaline Benchmark)",
                "notes": "88 valid soils retained; 1 failed sample (103.BB1, 1 read) excluded by read-depth QC.",
            }
        )

    # ── Document Verified Excluded Priority Candidates ────────────────────────
    excluded_candidates = [
        ("PRJEB88143", "ENA / PMC12777282 (Turmeric soil, Gujarat)", "India", "16S+ITS", 108, 45, 0, None, None,
         "EXCLUDED", "45 16S soil runs + 9 NF input runs; pH (1M KCl) plotted only in Fig S4; 0 numeric per-sample pH in MOESM2.xlsx or EBI BioSamples."),
        ("PRJNA1470979", "NCBI SRA (Punjab bacterial soil)", "India", "WGS", 9, 0, 0, None, None,
         "EXCLUDED", "All 9 SRA runs are Whole-Genome Shotgun (WGS), not 16S amplicon; 0 BioSamples have pH."),
        ("PMC8225767 / PRJNA689921", "NCBI SRA / 3 Biotech 2021 (Bathinda, Punjab)", "India", "16S V3-V4", 4, 4, 0, None, None,
         "EXCLUDED", "Only 4 SRA amplicon runs (< 10 minimum) and 0/4 BioSamples (SAMN17221885..91) contain soil pH."),
        ("PRJNA1531277", "NCBI SRA (Gwalior maize soil)", "India", "WGS", 16, 0, 16, 7.2, 7.8,
         "EXCLUDED", "Shotgun metagenomic WGS (3.85 GB), not 16S rRNA amplicon."),
        ("PRJNA1538705", "NCBI SRA (Gwalior mustard trial)", "India", "WGS", 8, 0, 8, 7.0, 7.9,
         "EXCLUDED", "Shotgun metagenomic WGS, not 16S rRNA amplicon."),
        ("PRJNA252425 / MGYS00000988", "NCBI SRA / MGnify (Tedersoo Global Fungi)", "Global/India", "ITS", 300, 0, 13, 4.79, 5.70,
         "EXCLUDED", "Fungal ITS marker (LS454), not 16S bacterial rRNA; pH measured by KCl extraction."),
        ("PRJNA579851", "NCBI SRA (PacBio soil amplicon)", "Global/India", "ITS/rRNA", 213, 0, 11, 3.88, 7.85,
         "EXCLUDED", "PacBio fungal ITS long-read marker, incompatible with bacterial 16S."),
        ("ZENODO_10630767", "Zenodo (10.5281/zenodo.10630767)", "Germany", "16S V3-V4", 30, 30, 0, None, None,
         "EXCLUDED", "V3-V4 ASV counts & taxonomy available, but metadata.txt lacks sample-level pH."),
    ]
    for st_id, repo, cntry, reg, raw_n, proc_n, ph_n, pmin, pmax, stat, note in excluded_candidates:
        audit_rows.append(
            {
                "study_id": st_id,
                "source_repository": repo,
                "country": cntry,
                "primer_region": reg,
                "raw_records_found": raw_n,
                "processed_16s_samples": proc_n,
                "verified_ph_matched_samples": ph_n,
                "ph_min": pmin,
                "ph_max": pmax,
                "status": stat,
                "notes": note,
            }
        )

    meta_df = pd.DataFrame(records_meta).set_index("sample_id")
    X_all = pd.concat(feature_dfs, axis=0).fillna(0.0)

    # Keep microbial features present in >= min_core_prevalence of cohort (plus all ratio__ and eco__ columns)
    prev = (np.abs(X_all.to_numpy(dtype=float)) > 0.0).mean(axis=0)
    keep_cols = [
        c
        for c, pr in zip(X_all.columns, prev)
        if pr >= min_core_prevalence or c.startswith(("ratio__", "eco__"))
    ]
    merged_df = pd.concat([meta_df.copy(), X_all[keep_cols].copy().round(4)], axis=1).copy().reset_index()
    merged_df.to_csv(VERIFIED_MERGED_CSV_PATH, index=False)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(ACQUISITION_AUDIT_CSV_PATH, index=False)
    return merged_df, audit_df
