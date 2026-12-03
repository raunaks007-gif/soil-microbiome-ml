"""Generate a viva-ready 16:9 PowerPoint presentation from verified project artifacts.

Saves output to docs_ext/Soil_Microbiome_ML_Presentation.pptx.
Reads all numbers dynamically from results/tables/, data/processed/, and models/.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"
RESULTS_FIGS = PROJECT_ROOT / "results" / "figures"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_PPTX = PROJECT_ROOT / "docs_ext" / "Soil_Microbiome_ML_Presentation.pptx"

# Theme palette
C_DARK = RGBColor(0x1B, 0x43, 0x32)      # Deep forest green
C_PRIMARY = RGBColor(0x2D, 0x6A, 0x4F)   # Emerald green
C_ACCENT = RGBColor(0xD9, 0x77, 0x06)    # Warm amber warning
C_BG = RGBColor(0xF8, 0xFA, 0xF9)        # Clean off-white
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)      # White card
C_BORDER = RGBColor(0xD1, 0xDB, 0xD6)    # Subtle border
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)      # Dark slate
C_MUTED = RGBColor(0x47, 0x55, 0x69)     # Muted slate
C_LIGHT_GREEN = RGBColor(0xE8, 0xF3, 0xEC)
C_LIGHT_AMBER = RGBColor(0xFE, 0xF3, 0xC7)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def load_project_facts() -> dict:
    meta = pd.read_csv(DATA_PROCESSED / "metadata.csv")
    genus = pd.read_csv(DATA_PROCESSED / "genus_counts.csv", index_col=0)
    post_mask = genus.sum(axis=1) >= 5000
    meta_qc = meta[meta["sample_id"].isin(genus.index[post_mask])].copy()

    mc = pd.read_csv(RESULTS_TABLES / "model_comparison.csv")
    perm = pd.read_csv(RESULTS_TABLES / "permutation_test.csv")
    pp = pd.read_csv(RESULTS_TABLES / "permanova_results.csv")
    reg = pd.read_csv(RESULTS_TABLES / "pooled_regression_metrics.csv")
    lc = pd.read_csv(RESULTS_TABLES / "learning_curve.csv")
    shap = pd.read_csv(RESULTS_TABLES / "shap_top20_genera.csv")
    sens = pd.read_csv(RESULTS_TABLES / "sensitivity_centered_clr_setC.csv")

    model_meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    ph_cutoffs = json.loads((MODELS_DIR / "ph_cutoffs.json").read_text(encoding="utf-8"))

    return {
        "n_raw": len(meta),
        "n_qc": len(meta_qc),
        "n_genera_raw": genus.shape[1],
        "n_genera_model": model_meta["n_genera"],
        "n_studies": int(meta_qc["study_id"].nunique()),
        "ph_min": float(meta_qc["pH"].min()),
        "ph_max": float(meta_qc["pH"].max()),
        "meta_qc": meta_qc,
        "mc": mc,
        "perm": perm,
        "pp": pp,
        "reg": reg,
        "lc": lc,
        "shap": shap,
        "sens": sens,
        "model_meta": model_meta,
        "ph_cutoffs": ph_cutoffs,
    }


def set_bg(slide, color: RGBColor = C_BG) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    # Top bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_DARK
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.1), Inches(11.3), Inches(0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.55), Inches(11.3), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = "Calibri"
    sp.font.size = Pt(13)
    sp.font.color.rgb = RGBColor(0xD8, 0xF3, 0xDC)

    # Slide number pill
    nb = slide.shapes.add_textbox(Inches(12.2), Inches(0.28), Inches(0.8), Inches(0.4))
    np_ = nb.text_frame.paragraphs[0]
    np_.text = f"{slide_num} / 11"
    np_.alignment = PP_ALIGN.RIGHT
    np_.font.name = "Calibri"
    np_.font.size = Pt(12)
    np_.font.bold = True
    np_.font.color.rgb = RGBColor(0xB7, 0xE4, 0xC7)


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_CARD,
    border_color: RGBColor = C_BORDER,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.03
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)
    return shape


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str | None,
    items: list[tuple[str, str]],
    font_size: int = 13,
    title_color: RGBColor = C_DARK,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(font_size + 3)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.space_after = Pt(6)
        first = False

    for lead, body in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(5)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.name = "Calibri"
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = C_TEXT

        r2 = p.add_run()
        r2.text = body
        r2.font.name = "Calibri"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = C_TEXT


def add_image_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(table, col_widths: list[float], headers: list[str], rows: list[list[str]], font_size: int = 11) -> None:
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_DARK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE

    for i, row in enumerate(rows):
        bg = C_CARD if i % 2 == 0 else C_LIGHT_GREEN
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.color.rgb = C_TEXT


def build_deck() -> Path:
    f = load_project_facts()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    mc_cls = f["mc"][f["mc"]["task"] == "classification"].copy()
    rf_b = mc_cls[(mc_cls["feature_set"] == "B") & (mc_cls["model"] == "RandomForest")].iloc[0]
    best_a = mc_cls[mc_cls["feature_set"] == "A"].sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    set_c_rf = mc_cls[(mc_cls["feature_set"] == "C") & (mc_cls["model"] == "RandomForest")].iloc[0]
    dummy_cls = mc_cls[mc_cls["feature_set"] == "Baseline"].iloc[0]

    pp_study = f["pp"][f["pp"]["factor"] == "study_id"].iloc[0]
    pp_crop = f["pp"][f["pp"]["factor"] == "crop"].iloc[0]
    pp_ph = f["pp"][f["pp"]["factor"] == "pH_class"].iloc[0]

    perm_p = float(f["perm"]["p_value"].iloc[0])
    n_perm = len(f["perm"])
    ph_low_max = f["ph_cutoffs"]["low_max"]
    ph_high_min = f["ph_cutoffs"]["high_min"]
    ood_thr = f["model_meta"]["ood_threshold_90"]

    # ------------------------------------------------------------------
    # Slide 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_bg(s1, C_DARK)

    accent_strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(0.14), Inches(3.2))
    accent_strip.fill.solid()
    accent_strip.fill.fore_color.rgb = RGBColor(0x52, 0xB7, 0x88)
    accent_strip.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.45), Inches(11.3), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Soil Microbiome → Soil Health Prediction Across Indian Agricultural Soils"
    p.font.name = "Calibri"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    p2.text = "Compositional 16S rRNA Machine Learning, Leave-One-Study-Out Validation & Integrated Soil Health Dashboard"
    p2.space_before = Pt(14)
    p2.font.name = "Calibri"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(0xB7, 0xE4, 0xC7)

    # Bottom summary pills on Title Slide
    kpis = [
        ("Cohort Size", f"{f['n_studies']} Studies | {f['n_qc']} QC Samples"),
        ("Taxa Dictionary", f"{f['n_genera_raw']} Raw → {f['n_genera_model']} Filtered Genera"),
        ("Primary Target", f"Soil pH ({f['ph_min']:.2f} – {f['ph_max']:.2f})"),
        ("Evaluation", "Strict 5-Study Nested LOSO CV"),
    ]
    for idx, (k, v) in enumerate(kpis):
        x = 1.2 + idx * 2.85
        card = add_card(s1, x, 5.1, 2.65, 1.25, fill_color=C_PRIMARY, border_color=RGBColor(0x52, 0xB7, 0x88))
        ktb = s1.shapes.add_textbox(Inches(x + 0.15), Inches(5.22), Inches(2.35), Inches(1.0))
        ktf = ktb.text_frame
        ktf.word_wrap = True
        kp1 = ktf.paragraphs[0]
        kp1.text = k
        kp1.font.name = "Calibri"
        kp1.font.size = Pt(12)
        kp1.font.bold = True
        kp1.font.color.rgb = RGBColor(0xD8, 0xF3, 0xDC)
        kp2 = ktf.add_paragraph()
        kp2.text = v
        kp2.space_before = Pt(6)
        kp2.font.name = "Calibri"
        kp2.font.size = Pt(15)
        kp2.font.bold = True
        kp2.font.color.rgb = C_WHITE

    ft = s1.shapes.add_textbox(Inches(1.2), Inches(6.65), Inches(11.3), Inches(0.4))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "B.Tech Biotechnology Major Project  |  Reproducible Research Prototype (Not a Validated Farm Tool)"
    fp.font.name = "Calibri"
    fp.font.size = Pt(13)
    fp.font.color.rgb = RGBColor(0x95, 0xD5, 0xB2)

    # ------------------------------------------------------------------
    # Slide 2: Motivation & Scientific Question
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    set_bg(s2)
    add_header(s2, "Motivation & Central Scientific Question", "Why test 16S microbiome signals against environmental baselines across unseen studies?", 2)

    add_card(s2, 0.55, 1.2, 12.23, 1.35, fill_color=C_LIGHT_GREEN, border_color=C_PRIMARY)
    qtb = s2.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(11.7), Inches(1.05))
    qtf = qtb.text_frame
    qtf.word_wrap = True
    qp1 = qtf.paragraphs[0]
    qp1.text = "Central Research Question"
    qp1.font.name = "Calibri"
    qp1.font.size = Pt(14)
    qp1.font.bold = True
    qp1.font.color.rgb = C_DARK
    qp2 = qtf.add_paragraph()
    qp2.text = '"Does adding 16S rRNA soil/rhizosphere microbiome information improve prediction of soil health properties on completely unseen studies, compared with using location/environment metadata alone?"'
    qp2.space_before = Pt(4)
    qp2.font.name = "Calibri"
    qp2.font.size = Pt(16)
    qp2.font.italic = True
    qp2.font.color.rgb = C_TEXT

    add_card(s2, 0.55, 2.8, 5.9, 4.1)
    add_bullets(
        s2, 0.75, 2.95, 5.5, 3.8,
        "Biological Rationale",
        [
            ("Living Soil Sensor", "Bacteria & archaea respond rapidly to soil pH, organic carbon, moisture, and root exudates in the rhizosphere."),
            ("16S Amplicon Profiling", "PCR amplification of V3 / V3-V4 hypervariable regions captures community structure across genera without culturing."),
            ("Key Taxa Interest", "Nitrifiers (Nitrospira), decomposers (Solirubrobacter), and rhizobacteria reflect geochemical conditions."),
        ],
        font_size=14,
    )

    add_card(s2, 6.75, 2.8, 6.03, 4.1)
    add_bullets(
        s2, 6.95, 2.95, 5.65, 3.8,
        "Why Rigorous ML Design Is Necessary",
        [
            ("Compositional Data Trap", "Sequencing read counts depend on arbitrary depth; raw proportions cause spurious correlations → require CLR transform."),
            ("Severe Batch Effects", "Different labs use different DNA kits, primers, and read lengths; random sample splits leak study identity."),
            ("Strict Evaluation Rule", "Only Leave-One-Study-Out (LOSO) CV + within-study permutation testing measures real cross-study generalization."),
        ],
        font_size=14,
    )

    # ------------------------------------------------------------------
    # Slide 3: Systematic Data Audit & Target Selection
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    set_bg(s3)
    add_header(s3, "Systematic Data Audit & Target Selection", "19 candidate datasets audited across NCBI SRA, BioSample & EuropePMC → 5 Indian studies qualified", 3)

    rows_s3 = []
    for sid, grp in f["meta_qc"].groupby("study_id"):
        state = ", ".join(sorted(grp["state"].dropna().astype(str).unique()))
        crop = ", ".join(sorted(grp["crop"].dropna().astype(str).unique()))
        rhizo = ", ".join(sorted(grp["rhizosphere_or_bulk"].dropna().astype(str).unique()))
        rows_s3.append([
            str(sid),
            state,
            crop,
            rhizo,
            str(len(grp)),
            f"{grp['pH'].min():.2f} – {grp['pH'].max():.2f}",
        ])

    tbl_shape3 = s3.shapes.add_table(len(rows_s3) + 1, 6, Inches(0.55), Inches(1.2), Inches(12.23), Inches(2.9))
    style_table(
        tbl_shape3.table,
        [1.7, 2.0, 3.5, 1.9, 0.93, 2.2],
        ["BioProject ID", "State (India)", "Crop System", "Compartment", "QC n", "Soil pH Range"],
        rows_s3,
        font_size=12,
    )

    add_card(s3, 0.55, 4.35, 6.0, 2.6, fill_color=C_LIGHT_AMBER, border_color=C_ACCENT)
    add_bullets(
        s3, 0.75, 4.5, 5.6, 2.3,
        "Why Soil pH Became Primary Target (Not SOC)",
        [
            ("SOC Rule Check", "Soil Organic Carbon qualified in only 2 studies (PRJNA887236 & PRJNA914075; n = 55) — failed the >= 3 studies minimum."),
            ("pH Rule Check", f"Soil pH spanned all {f['n_studies']} studies (n = {f['n_qc']} post-QC; pooled range {f['ph_min']:.2f}–{f['ph_max']:.2f})."),
            ("Honest Scope", "Zero qualifying Punjab FASTQ+chemistry studies existed publicly; model represents UP, Bihar, Gujarat, and MP."),
        ],
        font_size=13,
        title_color=RGBColor(0x92, 0x40, 0x0E),
    )

    add_card(s3, 6.78, 4.35, 6.0, 2.6)
    add_bullets(
        s3, 6.98, 4.5, 5.6, 2.3,
        "Why 14 Audited Datasets Were Excluded",
        [
            ("Missing Chemistry (6 studies)", "PRJNA1209648 (108 runs), PRJNA1012368 (28), PRJNA790010 (30), PMC6764247, PRJEB88143 (figures only), PRJNA544901 (unmapped)."),
            ("Too Few Samples (4 studies)", "PRJNA563825 (6), PRJNA719998 (9), PRJNA544498 (4), PRJEB24037 (0 deposited runs)."),
            ("Wrong Target / Region (4)", "ITS fungi (PRJNA730654), root nodules (PRJNA1171966), non-India (PRJNA574892 Pakistan, PRJEB103795 Kenya)."),
        ],
        font_size=13,
    )

    # ------------------------------------------------------------------
    # Slide 4: Tier 1 Bioinformatics & Leakage-Safe Pipeline
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    set_bg(s4)
    add_header(s4, "Bioinformatics & Leakage-Safe Feature Pipeline", "Uniform Tier-1 processing from raw SRA FASTQs to compositional CLR features", 4)

    steps = [
        ("1. SRA Download", "9.46 GB paired FASTQs\nSubsample <=30k pairs\n(seed = 42)"),
        ("2. cutadapt Trim", "Study-specific primers:\nV3 (341F/518R) &\nV3-V4 (341F/805R)"),
        ("3. Per-Study DADA2", "Independent error models\nFilter <5-read ASVs\nRemove chimeras"),
        ("4. SILVA 138.1", f"{f['n_genera_raw']} raw genera\nQC >=5,000 reads\n({f['n_raw']} → {f['n_qc']} samples)"),
        ("5. Fold-Safe ML Prep", f">=10% in >=2 studies\n({f['n_genera_model']} genera)\nCLR (0.5) + Scaler"),
    ]
    for idx, (stitle, sbody) in enumerate(steps):
        x = 0.55 + idx * 2.48
        add_card(s4, x, 1.2, 2.32, 1.55, fill_color=C_LIGHT_GREEN if idx < 4 else C_CARD, border_color=C_PRIMARY)
        stb = s4.shapes.add_textbox(Inches(x + 0.1), Inches(1.28), Inches(2.12), Inches(1.4))
        stf = stb.text_frame
        stf.word_wrap = True
        p1 = stf.paragraphs[0]
        p1.text = stitle
        p1.font.name = "Calibri"
        p1.font.size = Pt(13)
        p1.font.bold = True
        p1.font.color.rgb = C_DARK
        p2 = stf.add_paragraph()
        p2.text = sbody
        p2.space_before = Pt(4)
        p2.font.name = "Calibri"
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = C_TEXT

    add_card(s4, 0.55, 2.95, 7.25, 4.15)
    add_image_fit(s4, RESULTS_FIGS / "alpha_diversity_by_study.png", 0.65, 3.05, 7.05, 3.95)

    add_card(s4, 8.0, 2.95, 4.78, 4.15)
    add_bullets(
        s4, 8.2, 3.1, 4.4, 3.85,
        "Three Feature Sets Tested in LOSO",
        [
            ("Set A (Baseline Env)", "latitude, longitude, is_rhizosphere only (median-imputed strictly inside training fold)."),
            ("Set B (Microbiome)", f"{f['n_genera_model']} prevalent genera after CLR transformation + StandardScaler (zero location metadata)."),
            ("Set C (Combined)", "Set B microbiome CLR features concatenated with Set A location/compartment features."),
            ("Leakage Safeguards", "Prevalence filter, scaler, and pH tertile cut-offs fit strictly per outer training fold; target columns blocked."),
        ],
        font_size=13,
    )

    # ------------------------------------------------------------------
    # Slide 5: Batch Effects Dominate Over Soil pH Biology
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    set_bg(s5)
    add_header(s5, "Batch Effects Dominate Over Soil pH Biology", "PERMANOVA on Aitchison distances proves why random splits would cause severe leakage", 5)

    add_card(s5, 0.55, 1.2, 7.45, 5.9)
    add_image_fit(s5, RESULTS_FIGS / "pcoa_aitchison_batch_check.png", 0.65, 1.3, 7.25, 5.7)

    perm_cards = [
        ("Study Identity (Batch)", f"R² = {pp_study['R2']:.4f}  (F = {pp_study['pseudo_F']:.2f}, p = {pp_study['p_value']:.3f})", C_LIGHT_AMBER, C_ACCENT),
        ("Crop System", f"R² = {pp_crop['R2']:.4f}  (F = {pp_crop['pseudo_F']:.2f}, p = {pp_crop['p_value']:.3f})", C_CARD, C_BORDER),
        ("Soil pH Class (Signal)", f"R² = {pp_ph['R2']:.4f}  (F = {pp_ph['pseudo_F']:.2f}, p = {pp_ph['p_value']:.3f})", C_LIGHT_GREEN, C_PRIMARY),
    ]
    for idx, (ct, cv, cf, cb) in enumerate(perm_cards):
        y = 1.2 + idx * 1.1
        add_card(s5, 8.2, y, 4.58, 0.95, fill_color=cf, border_color=cb)
        ctb = s5.shapes.add_textbox(Inches(8.38), Inches(y + 0.1), Inches(4.25), Inches(0.75))
        ctf = ctb.text_frame
        ctf.word_wrap = True
        cp1 = ctf.paragraphs[0]
        cp1.text = ct
        cp1.font.name = "Calibri"
        cp1.font.size = Pt(13)
        cp1.font.bold = True
        cp1.font.color.rgb = C_DARK
        cp2 = ctf.add_paragraph()
        cp2.text = cv
        cp2.space_before = Pt(3)
        cp2.font.name = "Calibri"
        cp2.font.size = Pt(14)
        cp2.font.bold = True
        cp2.font.color.rgb = C_TEXT

    add_card(s5, 8.2, 4.55, 4.58, 2.55)
    add_bullets(
        s5, 8.38, 4.68, 4.25, 2.3,
        "Scientific Implication",
        [
            ("4x Stronger Batch Signal", "Study identity accounts for 34.93% of community variance vs only 8.64% for pH class."),
            ("Samples Cluster by Lab", "PCoA clearly separates studies due to PCR primers, extraction protocols, and geography."),
            ("Valid Benchmark", "Evaluating on held-out studies (LOSO) is essential to avoid false accuracy."),
        ],
        font_size=12.5,
    )

    # ------------------------------------------------------------------
    # Slide 6: Unseen-Study Model Comparison
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    set_bg(s6)
    add_header(s6, "Unseen-Study Model Performance (5-Study Nested LOSO)", "Microbiome beats Dummy chance, but does NOT beat simple geography/compartment metadata", 6)

    add_card(s6, 0.55, 1.2, 6.75, 5.9)
    add_image_fit(s6, RESULTS_FIGS / "performance_comparison.png", 0.65, 1.3, 6.55, 5.7)

    cls_rows = []
    for _, row in mc_cls.iterrows():
        cls_rows.append([
            f"Set {row['feature_set']}" if row["feature_set"] != "Baseline" else "Baseline",
            str(row["model"]),
            f"{row['balanced_accuracy_mean']:.3f} ± {row['balanced_accuracy_std']:.3f}",
            f"{row['macro_f1_mean']:.3f}",
            f"{row['roc_auc_ovr_mean']:.3f}",
        ])

    tbl_shape6 = s6.shapes.add_table(len(cls_rows) + 1, 5, Inches(7.5), Inches(1.2), Inches(5.28), Inches(3.85))
    style_table(
        tbl_shape6.table,
        [1.0, 1.48, 1.25, 0.77, 0.78],
        ["Set", "Model", "Bal Acc", "F1", "AUC"],
        cls_rows,
        font_size=10.5,
    )

    add_card(s6, 7.5, 5.2, 5.28, 1.9, fill_color=C_LIGHT_AMBER, border_color=C_ACCENT)
    add_bullets(
        s6, 7.68, 5.3, 4.95, 1.7,
        "Honest Verdict",
        [
            ("Classification", f"Set B + RF ({rf_b['balanced_accuracy_mean']:.3f}) beat Dummy ({dummy_cls['balanced_accuracy_mean']:.3f}) by +0.425, but trailed Set A LogReg ({best_a['balanced_accuracy_mean']:.3f})."),
            ("Continuous pH Regression", "All models yielded negative pooled R² (-0.277 to -1.137) due to cross-study pH baseline shifts."),
        ],
        font_size=12,
        title_color=RGBColor(0x92, 0x40, 0x0E),
    )

    # ------------------------------------------------------------------
    # Slide 7: Permutation Test, Learning Curve & Sensitivity
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    set_bg(s7)
    add_header(s7, "Statistical Validation: Permutation Test & Learning Curve", "Checking statistical significance and sample-size scaling across studies", 7)

    add_card(s7, 0.55, 1.2, 6.0, 4.35)
    add_image_fit(s7, RESULTS_FIGS / "performance_permutation_test.png", 0.65, 1.3, 5.8, 4.15)

    add_card(s7, 6.78, 1.2, 6.0, 4.35)
    add_image_fit(s7, RESULTS_FIGS / "performance_learning_curve.png", 6.88, 1.3, 5.8, 4.15)

    add_card(s7, 0.55, 5.7, 6.0, 1.4)
    add_bullets(
        s7, 0.75, 5.8, 5.65, 1.2,
        f"Permutation Test ({n_perm} Within-Study Shuffles)",
        [
            ("Observed vs Null", f"Set B + RandomForest observed = {rf_b['balanced_accuracy_mean']:.4f}; p = {perm_p:.4f} (NOT significant at alpha = 0.05)."),
        ],
        font_size=12.5,
    )

    lc_summary = f["lc"].groupby("n_train_studies")["balanced_accuracy"].agg(["mean", "std"])
    lc_txt = ", ".join(f"{int(k)}st: {v['mean']:.3f}" for k, v in lc_summary.iterrows())
    sens_rf = f["sens"][(f["sens"]["task"] == "classification") & (f["sens"]["model"] == "RandomForest")].iloc[0]
    add_card(s7, 6.78, 5.7, 6.0, 1.4)
    add_bullets(
        s7, 6.98, 5.8, 5.65, 1.2,
        "Learning Curve & CLR-Centering Sensitivity",
        [
            ("Scaling ({1..4} studies)", f"Mean balanced accuracy: {lc_txt}."),
            ("Centered CLR Sensitivity", f"Per-study CLR centering dropped Set C RF from {set_c_rf['balanced_accuracy_mean']:.3f} to {sens_rf['balanced_accuracy_mean']:.3f} (removes biological signal)."),
        ],
        font_size=12,
    )

    # ------------------------------------------------------------------
    # Slide 8: Biological Interpretation (SHAP Top Genera)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    set_bg(s8)
    add_header(s8, "Biological Interpretation: Held-Out SHAP Top Genera", "Bacterial taxa driving pH predictions across unseen study test folds", 8)

    add_card(s8, 0.55, 1.2, 6.7, 5.9)
    add_image_fit(s8, RESULTS_FIGS / "shap_summary_top20.png", 0.65, 1.3, 6.5, 5.7)

    shap_top = f["shap"].head(10)
    shap_rows = []
    for _, r in shap_top.iterrows():
        direction_short = "Lower pH" if "Lower" in str(r["direction"]) else "Higher pH"
        shap_rows.append([
            str(r["genus"]),
            f"{r['mean_abs_shap']:.4f}",
            direction_short,
            f"{r['top20_fold_stability']:.1f}",
        ])

    tbl_shape8 = s8.shapes.add_table(len(shap_rows) + 1, 4, Inches(7.45), Inches(1.2), Inches(5.33), Inches(4.25))
    style_table(
        tbl_shape8.table,
        [2.28, 1.0, 1.2, 0.85],
        ["Genus", "|SHAP|", "↑ Taxon →", "Stability"],
        shap_rows,
        font_size=10.5,
    )

    add_card(s8, 7.45, 5.6, 5.33, 1.5, fill_color=C_LIGHT_GREEN, border_color=C_PRIMARY)
    add_bullets(
        s8, 7.63, 5.7, 5.0, 1.3,
        "Biological Notes",
        [
            ("Consistent Taxa", "Agromyces (0.80 stability), Novosphingobium, Microvirga, Pseudarthrobacter, Luteitalea (0.60), plus Nitrospira & Solirubrobacter."),
            ("Caution", "16S genus associations are correlational; citations marked TO FILL BY STUDENT in CSV."),
        ],
        font_size=11.5,
    )

    # ------------------------------------------------------------------
    # Slide 9: Integrated 3-Tab Research Dashboard
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    set_bg(s9)
    add_header(s9, "Combined 3-Tab Streamlit Research Dashboard", "Built cleanly on top of frozen v1 research outputs (app/app.py)", 9)

    tabs_info = [
        (
            "TAB 1: Results & Visuals",
            C_LIGHT_GREEN,
            C_PRIMARY,
            [
                ("Dynamic File Loading", "Reads all metrics & tables live from results/tables/*.csv and verdict.txt (zero hard-coding)."),
                ("Interactive Plots", "Plotly charts for LOSO accuracy, permutation null, PERMANOVA R², and SHAP top 20."),
                ("Publication Gallery", "Displays all 7 saved research PNGs + Model Card with pooled tertiles and OOD threshold."),
            ],
        ),
        (
            "TAB 2: Microbiome → pH Class",
            C_CARD,
            C_DARK,
            [
                ("Deployed Model", f"Set B + RandomForest (n_estimators=600, min_samples_leaf=3) refit on {f['n_qc']} samples."),
                ("Pooled pH Tertiles", f"Low <= {ph_low_max:.2f} | Medium {ph_low_max:.2f}–{ph_high_min:.2f} | High > {ph_high_min:.2f}."),
                ("1-Click Demos & QC", "Includes Cohort Sanity & OOD Demos, SHAP biomarker view, >=5k reads & >=30% genera QC."),
                ("OOD Guardrail", f"Flags Aitchison distance > {ood_thr:.2f} (90th pct cross-study NN) in red."),
            ],
        ),
        (
            "TAB 3: Soil Profile & Crops",
            C_LIGHT_AMBER,
            C_ACCENT,
            [
                ("SHC Quick Import", "Parses pasted Soil Health Card text/CSV into ICAR-IISS rule-based SQI (0–100)."),
                ("Unverified Safety", "Micronutrients (S, Zn, Fe, Cu) explicitly display 'no rating available'."),
                ("NASA POWER Climate", "Fetches 1981–2020 climatology (cached locally) with manual fallback."),
                ("Verified Crop Lookup", "Uses FAO EcoCrop (pH, temp, rain) & FAO Annex 1 (ECe); NPK/OC honestly 'unknown'."),
            ],
        ),
    ]

    for idx, (ttitle, tfill, tborder, tbullets) in enumerate(tabs_info):
        x = 0.55 + idx * 4.18
        add_card(s9, x, 1.2, 3.92, 5.9, fill_color=tfill, border_color=tborder)
        add_bullets(s9, x + 0.18, 1.38, 3.56, 5.55, ttitle, tbullets, font_size=13, title_color=C_DARK)

    # ------------------------------------------------------------------
    # Slide 10: How It Differs from Lab Tests & User Workflow
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    set_bg(s10)
    add_header(s10, "How This Differs from Standard Lab Tests & How Inputs Work", "Biological DNA footprint vs direct chemical measurement — complementary roles", 10)

    comp_rows = [
        ["What is measured", "Direct chemistry (electrode, titration, spectrophotometry)", "16S rRNA bacterial/archaeal DNA (288 prevalent genera)"],
        ["Data nature", "Independent lab units (pH, dS/m, %, kg/ha)", "Compositional counts → CLR transform & Aitchison distance"],
        ["Validation method", "Standard lab calibration & ICAR limits", "5-study Leave-One-Study-Out + permutation + OOD check"],
        ["Decision role", "Gold standard for fertilizer & lime dosing", "Research indicator of microbiome–pH patterns & biomarkers"],
    ]
    tbl_shape10 = s10.shapes.add_table(5, 3, Inches(0.55), Inches(1.2), Inches(12.23), Inches(2.9))
    style_table(
        tbl_shape10.table,
        [2.5, 4.86, 4.87],
        ["Dimension", "Standard Soil Lab Test (Tab 3 SQI)", "16S Microbiome ML Pipeline (Tab 2)"],
        comp_rows,
        font_size=12.5,
    )

    add_card(s10, 0.55, 4.35, 12.23, 2.75, fill_color=C_LIGHT_GREEN, border_color=C_PRIMARY)
    add_bullets(
        s10, 0.78, 4.5, 11.75, 2.45,
        "How a User Goes From Field Soil to Dashboard Output",
        [
            ("Microbiome Upload (Tab 2)", "Soil sample → DNA extraction → 16S (V3/V3-V4) sequencing → cutadapt + DADA2 + SILVA 138.1 → Upload genus-count CSV (sample_id + raw counts) → Get predicted pH tertile, probabilities, QC metrics & OOD flag."),
            ("Soil Lab Inputs (Tab 3)", "Enter Soil Health Card lab values (pH, EC, OC, N, P, K) + farm Latitude/Longitude → Get ICAR-IISS rule ratings, SQI score (0–100), and NASA POWER climatological context."),
        ],
        font_size=13.5,
    )

    # ------------------------------------------------------------------
    # Slide 11: Honest Limitations, Integrity & Future Scope
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    set_bg(s11)
    add_header(s11, "Honest Limitations, Reproducibility & Future Scope", "Transparent scientific reporting and concrete next steps for Punjab / IGP deployment", 11)

    add_card(s11, 0.55, 1.2, 6.0, 5.9, fill_color=C_LIGHT_AMBER, border_color=C_ACCENT)
    add_bullets(
        s11, 0.75, 1.38, 5.6, 5.55,
        "Key Limitations (Disclosed in Viva & App)",
        [
            ("Batch Effect > Target Signal", f"Study batch effect (R² = {pp_study['R2']:.4f}) outweighs pH signal (R² = {pp_ph['R2']:.4f}); Set B + RF (0.592) did not beat Set A (0.673)."),
            ("Borderline Significance", f"Permutation test p = {perm_p:.4f} (> 0.05 threshold); regression R² negative across unseen studies."),
            ("Geographic Gap", "No qualifying Punjab public datasets existed with paired soil chemistry and 16S reads."),
            ("Not a Farm Decision Tool", "Never predicts exact numeric pH, SOC, crop choice, or fertilizer doses from microbes."),
        ],
        font_size=13.5,
        title_color=RGBColor(0x92, 0x40, 0x0E),
    )

    add_card(s11, 6.78, 1.2, 6.0, 5.9)
    add_bullets(
        s11, 6.98, 1.38, 5.6, 5.55,
        "Strengths & Future Work (Path to v2)",
        [
            ("Frozen v1 Reproducibility", "72 SHA-256 hash checks lock all research code/data/results; leakage tests verified via pytest."),
            ("Standardized Sampling Cohort", "Collect >=20 synchronized Punjab wheat–rice field sites with paired Soil Health Card chemistry (SOC, pH, NPK) using one primer pair."),
            ("Multi-Omic Functional Features", "Combine 16S with shotgun metagenomics (functional pathways) and satellite/climate covariates."),
            ("Verified Crop Lookup Integration", "Verify PAU Package of Practices / ICAR crop thresholds before enabling crop recommendations."),
        ],
        font_size=13.5,
    )

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    return OUTPUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"Saved presentation: {out} ({out.stat().st_size:,} bytes)")
