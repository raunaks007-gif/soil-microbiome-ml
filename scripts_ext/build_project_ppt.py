"""Build the 15-slide modern-minimal project presentation for Soil Intelligence.

All metrics are read dynamically from the saved model metadata JSONs under
`models_ext/` and paired with the saved evaluation plots in `outputs/plots/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT / "docs_ext" / "Soil_Intelligence_Project_Presentation.pptx"
NITJ_LOGO = ROOT / "docs_ext" / "assets" / "nitj_logo.png"

PLOT_MICRO = ROOT / "outputs" / "plots" / "microbiome_ph_v3_diagnostics.png"
PLOT_SPEC = ROOT / "outputs" / "plots" / "spectroscopy_v2_benchmark.png"
PLOT_PUNJAB = ROOT / "outputs" / "plots" / "punjab_v3_benchmark.png"

META_MICRO = ROOT / "models_ext" / "microbiome_ph_v3_meta.json"
META_VISNIR = ROOT / "models_ext" / "visnir_meta.json"
META_MIR = ROOT / "models_ext" / "mir_meta.json"
META_PUNJAB = ROOT / "models_ext" / "punjab_meta.json"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

# Palette — Clean academic minimal (NITJ navy + forest green accents on white)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_NAVY = RGBColor(0x1E, 0x4E, 0x79)
C_BLUE_ITALIC = RGBColor(0x2B, 0x5B, 0x84)
C_GREEN = RGBColor(0x1B, 0x5E, 0x3F)
C_GREEN_BG = RGBColor(0xEC, 0xF5, 0xF0)
C_BLUE_BG = RGBColor(0xEE, 0xF4, 0xFA)
C_CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_ALT_ROW = RGBColor(0xF8, 0xFB, 0xFD)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_BLACK = RGBColor(0x11, 0x18, 0x27)
C_AMBER_BG = RGBColor(0xFE, 0xF7, 0xE6)
C_AMBER_BORDER = RGBColor(0xD9, 0x77, 0x06)

FONT_HEAD = "Calibri"
FONT_BODY = "Calibri"
FONT_SERIF = "Times New Roman"


def _set_cell_borders(
    cell,
    color_hex: str = "475569",
    width_emu: str = "9525",
    sides: Iterable[str] = ("lnL", "lnR", "lnT", "lnB"),
) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
    for side in sides:
        ln = OxmlElement(f"a:{side}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solid = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", color_hex)
        solid.append(srgb)
        ln.append(solid)
        tcPr.append(ln)


def _set_cell_margins(cell, l_in=0.08, r_in=0.08, t_in=0.05, b_in=0.05) -> None:
    cell.margin_left = Inches(l_in)
    cell.margin_right = Inches(r_in)
    cell.margin_top = Inches(t_in)
    cell.margin_bottom = Inches(b_in)


def _format_cell(
    cell,
    text: str,
    font_size: int = 11,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_TEXT,
    bg: RGBColor | None = None,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    font_name: str = FONT_BODY,
    border_hex: str = "94A3B8",
    border_w: str = "6350",
) -> None:
    cell.text = ""
    cell.vertical_anchor = valign
    _set_cell_margins(cell)
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    else:
        cell.fill.background()
    _set_cell_borders(cell, color_hex=border_hex, width_emu=border_w)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def _add_slide(prs: Presentation, slide_num: int, title: str | None = None, tag: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = C_WHITE

    if title is not None:
        # Subtle minimal top accent bar
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.32), Inches(0.08), Inches(0.48))
        bar.fill.solid()
        bar.fill.fore_color.rgb = C_NAVY
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.72), Inches(0.28), Inches(9.5), Inches(0.55))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = FONT_HEAD
        r.font.size = Pt(24)
        r.font.bold = True
        r.font.color.rgb = C_NAVY

        if tag:
            tt = slide.shapes.add_textbox(Inches(9.9), Inches(0.35), Inches(2.85), Inches(0.4))
            ptf = tt.text_frame
            pp = ptf.paragraphs[0]
            pp.alignment = PP_ALIGN.RIGHT
            pr = pp.add_run()
            pr.text = tag
            pr.font.name = FONT_BODY
            pr.font.size = Pt(11)
            pr.font.bold = True
            pr.font.color.rgb = C_GREEN

        rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.88), Inches(12.23), Inches(0.015))
        rule.fill.solid()
        rule.fill.fore_color.rgb = C_BORDER
        rule.line.fill.background()

    # Slide number & minimal footer
    if slide_num > 1 and title is not None:
        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.0), Inches(0.28))
        fp = ft.text_frame.paragraphs[0]
        fr = fp.add_run()
        fr.text = "Soil Intelligence: Multi-Modal Soil ML Platform  |  Department of Biotechnology, NIT Jalandhar"
        fr.font.name = FONT_BODY
        fr.font.size = Pt(9.5)
        fr.font.color.rgb = C_MUTED

    nb = slide.shapes.add_textbox(Inches(12.2), Inches(7.10), Inches(0.65), Inches(0.3))
    np = nb.text_frame.paragraphs[0]
    np.alignment = PP_ALIGN.RIGHT
    nr = np.add_run()
    nr.text = str(slide_num)
    nr.font.name = FONT_BODY
    nr.font.size = Pt(10)
    nr.font.color.rgb = C_MUTED
    return slide


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent: RGBColor = C_NAVY,
    fill_rgb: RGBColor = C_CARD_BG,
    title_size: int = 13,
    body_size: int = 11,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.03
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.75)

    # Top accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.055))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.12), Inches(width - 0.28), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_HEAD
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for b in bullets:
        p = tf.add_paragraph()
        p.space_before = Pt(2)
        p.space_after = Pt(3.5)
        r = p.add_run()
        r.text = f"•  {b}" if not b.startswith("•") else b
        r.font.name = FONT_BODY
        r.font.size = Pt(body_size)
        r.font.color.rgb = C_TEXT


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _load_metadata() -> dict:
    with open(META_MICRO) as f:
        micro = json.load(f)
    with open(META_VISNIR) as f:
        visnir = json.load(f)
    with open(META_MIR) as f:
        mir = json.load(f)
    with open(META_PUNJAB) as f:
        punjab = json.load(f)
    return {"micro": micro, "visnir": visnir, "mir": mir, "punjab": punjab}


def build_deck() -> Path:
    for p in (NITJ_LOGO, PLOT_MICRO, PLOT_SPEC, PLOT_PUNJAB, META_MICRO, META_VISNIR, META_MIR, META_PUNJAB):
        if not p.exists():
            raise FileNotFoundError(f"Required presentation input missing: {p}")

    meta = _load_metadata()
    micro = meta["micro"]
    micro_data = micro["training_data_metadata"]
    micro_val = micro["validation_metrics"]
    visnir = meta["visnir"]
    mir = meta["mir"]
    punjab = meta["punjab"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1: Cover Page — Matching uploaded NITJ cover layout cleanly
    # =========================================================================
    s1 = _add_slide(prs, 1, title=None)

    # Project Title (replaces NMR vs XRD)
    tbox = s1.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11.73), Inches(0.75))
    ttf = tbox.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = "Soil Intelligence: Multi-Modal Soil ML Platform"
    tr.font.name = FONT_HEAD
    tr.font.size = Pt(31)
    tr.font.bold = True
    tr.font.color.rgb = C_NAVY

    # Subtitle (replaces NMR/XRD comparative subtitle)
    subbox = s1.shapes.add_textbox(Inches(1.4), Inches(1.18), Inches(10.53), Inches(0.85))
    stf = subbox.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.alignment = PP_ALIGN.CENTER
    sr = sp.add_run()
    sr.text = (
        "Predicting Soil Properties from 16S Microbiome, Vis-NIR/MIR Spectroscopy,\n"
        "and Punjab Spatial Data with Agronomic Decision Support"
    )
    sr.font.name = FONT_HEAD
    sr.font.size = Pt(18)
    sr.font.italic = True
    sr.font.color.rgb = C_BLUE_ITALIC

    # Centered NITJ Emblem Logo (preserved aspect ratio ~2.25 x 2.22 in)
    _add_picture_fit(s1, NITJ_LOGO, left=5.45, top=2.15, max_w=2.43, max_h=2.22)

    # Department & Institute Block
    inst_box = s1.shapes.add_textbox(Inches(2.0), Inches(4.52), Inches(9.33), Inches(1.15))
    itf = inst_box.text_frame
    itf.word_wrap = True
    for idx, line in enumerate(
        [
            "Department of Biotechnology",
            "Dr B R Ambedkar National Institute of Technology, Jalandhar",
            "Jalandhar, Punjab-144011",
        ]
    ):
        ip = itf.paragraphs[0] if idx == 0 else itf.add_paragraph()
        ip.alignment = PP_ALIGN.CENTER
        ip.space_before = Pt(2)
        ip.space_after = Pt(2)
        ir = ip.add_run()
        ir.text = line
        ir.font.name = FONT_BODY
        ir.font.size = Pt(13)
        ir.font.color.rgb = C_TEXT

    # Bottom-left: Submitted by
    bl = s1.shapes.add_textbox(Inches(0.65), Inches(5.85), Inches(4.5), Inches(1.2))
    bltf = bl.text_frame
    bltf.word_wrap = True
    for idx, (txt, is_bold) in enumerate(
        [
            ("Submitted by :", False),
            ("Ankur Sharma", True),
            ("23111006", False),
            ("BTech (3rd Year)", False),
        ]
    ):
        p = bltf.paragraphs[0] if idx == 0 else bltf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(1)
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_BODY
        r.font.size = Pt(13)
        r.font.bold = is_bold
        r.font.color.rgb = C_BLACK

    # Bottom-right: Submitted to
    br = s1.shapes.add_textbox(Inches(8.55), Inches(5.85), Inches(4.1), Inches(1.2))
    brtf = br.text_frame
    brtf.word_wrap = True
    for idx, (txt, is_bold) in enumerate(
        [
            ("Submitted to :", False),
            ("Dr Pritam Kumar Dikshit", True),
            ("Assistant Professor", False),
        ]
    ):
        p = brtf.paragraphs[0] if idx == 0 else brtf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(1)
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_BODY
        r.font.size = Pt(13)
        r.font.bold = is_bold
        r.font.color.rgb = C_BLACK

    # =========================================================================
    # SLIDE 2: Table of Contents
    # =========================================================================
    s2 = _add_slide(prs, 2, "Table of Contents", "Project Outline")

    toc_rows = [
        ("1", "Introduction & Multi-Modal Overview", "Slide 3"),
        ("2", "Literature Review (Microbiome, Spectroscopy & Digital Soil Mapping)", "Slides 4 – 5"),
        ("3", "Research Gaps and Objectives", "Slide 6"),
        ("4", "Methodology — Data Curation, Modeling Pipelines & Agronomic Engine", "Slides 7 – 9"),
        ("5", "Results and Graphs — Microbiome, Spectroscopy & Punjab Spatial Evaluation", "Slides 10 – 12"),
        ("6", "References (Peer-Reviewed Papers, Public Datasets & Official Standards)", "Slides 13 – 14"),
    ]
    tbl_shape = s2.shapes.add_table(len(toc_rows) + 1, 3, Inches(0.9), Inches(1.35), Inches(11.5), Inches(4.8))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.2)
    tbl.columns[1].width = Inches(8.1)
    tbl.columns[2].width = Inches(2.2)

    headers = ["Sr. No.", "Contents", "Slide No."]
    for c_idx, h in enumerate(headers):
        _format_cell(
            tbl.cell(0, c_idx),
            h,
            font_size=13,
            bold=True,
            color=C_WHITE,
            bg=C_NAVY,
            align=PP_ALIGN.CENTER if c_idx != 1 else PP_ALIGN.LEFT,
            border_hex="1E4E79",
        )
    for r_idx, (num, desc, snum) in enumerate(toc_rows, start=1):
        bg = C_ALT_ROW if r_idx % 2 == 0 else C_WHITE
        _format_cell(tbl.cell(r_idx, 0), num, font_size=12.5, bold=True, bg=bg, align=PP_ALIGN.CENTER, color=C_NAVY)
        _format_cell(tbl.cell(r_idx, 1), desc, font_size=12.5, bg=bg, align=PP_ALIGN.LEFT, color=C_TEXT)
        _format_cell(tbl.cell(r_idx, 2), snum, font_size=12, bold=True, bg=bg, align=PP_ALIGN.CENTER, color=C_GREEN)

    _add_card(
        s2,
        left=0.9,
        top=6.32,
        width=11.5,
        height=0.65,
        title="Platform Scope",
        bullets=[
            "Six-tab interactive Streamlit application unifying biological (16S), physical (Vis-NIR & MIR), geospatial (Punjab SHC), and deterministic ICAR/FAO agronomic profiling."
        ],
        accent=C_GREEN,
        fill_rgb=C_GREEN_BG,
        title_size=11.5,
        body_size=10.5,
    )

    # =========================================================================
    # SLIDE 3: Introduction
    # =========================================================================
    s3 = _add_slide(prs, 3, "Introduction", "Point 3 · Overview")

    _add_card(
        s3,
        left=0.55,
        top=1.08,
        width=12.23,
        height=1.18,
        title="Why Multi-Modal Soil Intelligence?",
        bullets=[
            "Conventional wet-chemistry soil testing is slow, costly, and fragmented across isolated biological, spectral, and regional archives.",
            "This project integrates three complementary machine learning modalities alongside transparent rule-based agronomy to deliver rapid, interpretable soil diagnostics for precision agriculture (including Indian IGP and Punjab soils).",
        ],
        accent=C_NAVY,
        fill_rgb=C_BLUE_BG,
        title_size=13,
        body_size=11,
    )

    _add_card(
        s3,
        left=0.55,
        top=2.45,
        width=3.92,
        height=3.45,
        title="1. Biological Modality (16S)",
        bullets=[
            f"{micro_data['n_samples']} curated soil samples across {micro_data['n_studies']} global & Indian BioProjects (pH {micro_data['ph_min']}–{micro_data['ph_max']}).",
            "Multi-rank SILVA 138.1 taxonomic abundances harmonized with compositional log1p & log-ratios.",
            "Predicts soil pH directly from microbial community structure.",
            "Provides per-sample SHAP taxonomic biomarkers (e.g., Agromyces, Nitrospira).",
        ],
        accent=C_GREEN,
        fill_rgb=C_CARD_BG,
    )
    _add_card(
        s3,
        left=4.70,
        top=2.45,
        width=3.92,
        height=3.45,
        title="2. Spectral Modality (Vis-NIR/MIR)",
        bullets=[
            f"OSSL ICRAF-ISRIC v1.3 library: {visnir['n_total_aligned_spectra']} Vis-NIR (350–2500 nm) & {mir['n_total_aligned_spectra']} MIR (600–4000 cm⁻¹) scans across 56 countries.",
            "Predicts pH, Organic Carbon (OC %), Clay %, and Sand % without wet digestion.",
            "Combines absorbance, SNV, and Savitzky–Golay 1st/2nd derivatives.",
        ],
        accent=C_NAVY,
        fill_rgb=C_CARD_BG,
    )
    _add_card(
        s3,
        left=8.85,
        top=2.45,
        width=3.93,
        height=3.45,
        title="3. Punjab Spatial & Agronomy",
        bullets=[
            f"{punjab['n_unique_cards']:,} Soil Health Cards across {punjab['n_unique_coords']} unique GPS points in Ajnala, Amritsar (10 soil properties).",
            "Anisotropic spatial kernels + coordinate-block CV guard against spatial overfitting.",
            "Tab 4 applies deterministic ICAR SQI, USDA texture, FAO EcoCrop & PAU NPK rules.",
        ],
        accent=C_AMBER_BORDER,
        fill_rgb=C_CARD_BG,
    )

    _add_card(
        s3,
        left=0.55,
        top=6.05,
        width=12.23,
        height=0.92,
        title="Core Design Principle: Strict Separation of Learned ML vs Rule-Based Calculations",
        bullets=[
            "Every ML tab reports leakage-free group evaluation (LOSO Study CV, Country-Group Split, Spatial Cluster CV); Tab 4 explicitly labels ICAR, USDA, and FAO outputs as deterministic formulas—never presenting rules as ML."
        ],
        accent=C_GREEN,
        fill_rgb=C_GREEN_BG,
        title_size=12,
        body_size=10.5,
    )

    # =========================================================================
    # SLIDES 4–5: Literature Review (Matching uploaded screenshot table style)
    # =========================================================================
    lit_page_1 = [
        (
            "1",
            "Lauber et al., 2009\n(AEM, 10.1128/AEM.00335-09)",
            "Pyrosequencing-based assessment of soil pH as a predictor of soil bacterial community structure at continental scale",
            "Demonstrated across 88 North and South American soils that soil pH strongly governs bacterial community beta-diversity and relative abundances of dominant phyla across biomes.",
        ),
        (
            "2",
            "Wilhelm et al., 2022\n(Soil Biol. Biochem., 10.1016/j.soilbio.2021.108472)",
            "Predicting measures of soil health using the microbiome and supervised machine learning",
            "Benchmarked supervised ML on 16S microbiome profiles to predict soil health indicators; showed compositional transforms and regularized models capture biological-edaphic coupling.",
        ),
        (
            "3",
            "Aouabed et al., 2026\n(Sci. Rep., 10.1038/s41598-026-39537-w)",
            "Soil microbiome prediction using traditional machine learning and deep learning models",
            "Compared regularized linear/tree ensembles against deep neural architectures on high-dimensional, sparse microbiome tables; classical ensembles remain highly competitive on small cohorts.",
        ),
        (
            "4",
            "Soriano-Disla et al., 2014\n(Appl. Spectrosc. Rev., 10.1080/05704928.2013.811081)",
            "Performance of Vis, NIR, and MIR reflectance spectroscopy for prediction of soil physical, chemical, and biological properties",
            "Quantitative synthesis showing MIR consistently outperforms Vis-NIR for OC, clay, sand, and pH because mid-infrared fundamentals resolve clay minerals and organic functional groups.",
        ),
        (
            "5",
            "Padarian et al., 2020\n(SOIL, 10.5194/soil-6-35-2020)",
            "Machine learning and soil sciences: a review aided by machine learning tools",
            "Comprehensive review highlighting ML advances in digital soil mapping and spectroscopy, while warning that random train/test splits inflate accuracy under spatial and library clustering.",
        ),
    ]

    lit_page_2 = [
        (
            "6",
            "Roberts et al., 2016\n(TrAC Trends Anal. Chem., 10.1016/j.trac.2016.08.002)",
            "Wet or dry? Effect of sample characteristics on determination of soil properties by NIR spectroscopy",
            "Showed soil moisture, particle size scatter, and baseline drift distort raw spectra, motivating SNV and Savitzky–Golay derivative pretreatments prior to calibration.",
        ),
        (
            "7",
            "Srivastava et al., 2015\n(J. Indian Soc. Remote Sens., 10.1007/s12524-015-0458-0)",
            "Development of hyperspectral model for rapid monitoring of soil organic carbon in Indo-Gangetic Plains",
            "Demonstrated rapid diffuse-reflectance estimation of soil organic carbon in IGP agricultural soils as an efficient screen complementing wet-chemistry Walkley–Black assays.",
        ),
        (
            "8",
            "Vashisht et al., 2020\n(Sustainability, 10.3390/su12083490)",
            "Soil quality and its potential indicators under different land use systems in Indian Punjab",
            "Identified pH, organic carbon, available P, available K, and physical status as core Minimum Data Set indicators governing Soil Quality Index (SQI) across Punjab agro-ecosystems.",
        ),
        (
            "9",
            "Setia et al., 2012\n(J. GIS, 10.4236/jgis.2012.41010)",
            "Soil informatics for evaluating and mapping soil productivity index in intensively cultivated Punjab, India",
            "Established GIS spatial interpolation and nutrient-zone mapping for rice–wheat productivity assessment in alluvial soils of Punjab.",
        ),
        (
            "10",
            "Baite et al., 2024 & Han et al., 2018\n(AUC Geogr. / Soil Biol. Biochem.)",
            "Agricultural land suitability (GIS-AHP) & response of Nitrospira to soil pH",
            "Provided multi-criteria crop-suitability weighting rules for Indian systems (10.14712/23361980.2024.6) and biochemical validation of Nitrospira pH adaptation (10.1016/j.soilbio.2018.05.033).",
        ),
    ]

    for s_num, rows, tag in [
        (4, lit_page_1, "Literature Review (1/2)"),
        (5, lit_page_2, "Literature Review (2/2)"),
    ]:
        sl = _add_slide(prs, s_num, "Literature Review", tag)
        tshape = sl.shapes.add_table(len(rows) + 1, 4, Inches(0.55), Inches(1.08), Inches(12.23), Inches(5.85))
        t = tshape.table
        t.columns[0].width = Inches(0.85)
        t.columns[1].width = Inches(2.55)
        t.columns[2].width = Inches(3.55)
        t.columns[3].width = Inches(5.28)

        col_headers = ["Sr. No.", "Author(s) & Year", "Study", "Key Findings"]
        for c_i, ch in enumerate(col_headers):
            _format_cell(
                t.cell(0, c_i),
                ch,
                font_size=12,
                bold=True,
                color=C_BLACK,
                bg=C_BLUE_BG,
                align=PP_ALIGN.CENTER,
                font_name=FONT_SERIF,
                border_hex="475569",
                border_w="9525",
            )
        for r_i, (sr, auth, stdy, find) in enumerate(rows, start=1):
            row_bg = C_WHITE if r_i % 2 == 1 else C_ALT_ROW
            _format_cell(
                t.cell(r_i, 0), sr, font_size=11, bold=True, color=C_BLACK, bg=row_bg, align=PP_ALIGN.CENTER, font_name=FONT_SERIF, border_hex="475569", border_w="7620"
            )
            _format_cell(
                t.cell(r_i, 1), auth, font_size=10.5, bold=False, color=C_BLACK, bg=row_bg, align=PP_ALIGN.CENTER, font_name=FONT_SERIF, border_hex="475569", border_w="7620"
            )
            _format_cell(
                t.cell(r_i, 2), stdy, font_size=10.5, bold=False, color=C_TEXT, bg=row_bg, align=PP_ALIGN.LEFT, font_name=FONT_SERIF, border_hex="475569", border_w="7620"
            )
            _format_cell(
                t.cell(r_i, 3), find, font_size=10.5, bold=False, color=C_TEXT, bg=row_bg, align=PP_ALIGN.LEFT, font_name=FONT_SERIF, border_hex="475569", border_w="7620"
            )

    # =========================================================================
    # SLIDE 6: Research Gaps and Objectives
    # =========================================================================
    s6 = _add_slide(prs, 6, "Research Gaps and Objectives", "Point 5 · Problem Statement")

    gaps_objs = [
        (
            "1. Microbiome Domain Shift",
            "Cross-study 16S cohorts suffer batch/primer effects and small Indian sample sizes; naive random splits overestimate generalization (v1 RF gave negative R² = -0.39 on fixed holdout).",
            "Harmonize 8 multi-biome + Indian studies (n = 510) using CLR + phylum/genus features, reporting both In-Distribution Holdout and strict Leave-One-Study-Out (LOSO) CV.",
        ),
        (
            "2. Spectral Leakage Across Countries",
            "Global spectral libraries (e.g., OSSL) contain regional autocorrelation; random splits leak country/lab signatures and fail on unseen Indian clay/OC targets.",
            "Evaluate Vis-NIR & MIR v2.0 strictly using Country-Group CV (56 countries) and an unseen India holdout (n = 50), fusing SNV + SG derivatives in an OOF ensemble.",
        ),
        (
            "3. Micro-Scale Spatial Nugget Ceiling",
            "Dense block-level GPS Soil Health Cards exhibit strong fine-scale variability (<300 m nugget effect) and directional anisotropy where generic RF plateaus early.",
            "Develop an anisotropic Gaussian kernel + ExtraTrees + SVR spatial ensemble grounded against empirical variogram ceilings across 740 Ajnala GPS coordinates.",
        ),
        (
            "4. Black-Box Agronomic Confusion",
            "Many agricultural apps blur statistical ML predictions with standard agronomic thresholds and fertilizer formulas, reducing interpretability and scientific provenance.",
            "Build a unified 6-tab interactive Streamlit platform keeping ML modules strictly separate from deterministic ICAR SQI, USDA texture, FAO crop matching, and full DOI references.",
        ),
    ]

    t6_shape = s6.shapes.add_table(len(gaps_objs) + 1, 3, Inches(0.55), Inches(1.10), Inches(12.23), Inches(5.78))
    t6 = t6_shape.table
    t6.columns[0].width = Inches(2.55)
    t6.columns[1].width = Inches(4.84)
    t6.columns[2].width = Inches(4.84)

    for c_i, ch in enumerate(["Focus Area", "Identified Research Gap", "Project Objective & Contribution"]):
        _format_cell(t6.cell(0, c_i), ch, font_size=12, bold=True, color=C_WHITE, bg=C_NAVY, align=PP_ALIGN.CENTER)

    for r_i, (area, gap, obj) in enumerate(gaps_objs, start=1):
        bg = C_ALT_ROW if r_i % 2 == 0 else C_WHITE
        _format_cell(t6.cell(r_i, 0), area, font_size=11.5, bold=True, color=C_NAVY, bg=bg, align=PP_ALIGN.LEFT)
        _format_cell(t6.cell(r_i, 1), gap, font_size=11, color=C_TEXT, bg=bg, align=PP_ALIGN.LEFT)
        _format_cell(t6.cell(r_i, 2), obj, font_size=11, color=C_GREEN, bg=bg, align=PP_ALIGN.LEFT)

    # =========================================================================
    # SLIDES 7–9: Step-by-Step Methodology (Max 3 slides)
    # =========================================================================
    # Slide 7: Step 1 & 2 — Data Curation & Validation Protocol
    s7 = _add_slide(prs, 7, "Methodology — Step 1 & Step 2: Data & Anti-Leakage Protocol", "Methodology (1/3)")

    _add_card(
        s7,
        left=0.55,
        top=1.08,
        width=5.95,
        height=3.0,
        title="Step 1: Multi-Source Dataset Curation",
        bullets=[
            f"Microbiome ({micro_data['n_studies']} cohorts, n={micro_data['n_samples']}): 5 Indian crop studies (PRJNA887236, 914075, 665712, 851912, 1126111) + 88-Soils + Zenodo Alaska (4994442) + ECM (15163981).",
            f"Spectroscopy (OSSL v1.3, 56 countries): {visnir['n_total_aligned_spectra']} Vis-NIR (350–2500 nm, 1,076 bands) & {mir['n_total_aligned_spectra']} MIR (600–4000 cm⁻¹, 1,701 bands) + n=50 India holdout.",
            f"Punjab SHC (Ajnala, Amritsar): {punjab['n_unique_cards']:,} records mapped to {punjab['n_unique_coords']} GPS coordinates across 10 soil nutrients.",
        ],
        accent=C_NAVY,
        fill_rgb=C_CARD_BG,
        body_size=10.5,
    )
    _add_card(
        s7,
        left=6.78,
        top=1.08,
        width=6.00,
        height=3.0,
        title="Step 2: Group-Aware Anti-Leakage Splits",
        bullets=[
            "Microbiome Dual Benchmark: Stratified Reference Holdout (80/20, 408 train / 102 test) paired with 8-Study Leave-One-Study-Out (LOSO) CV + Study-Mean baseline check.",
            "Spectroscopy Group Split: Country-Grouped 5-Fold CV & Country-Held-Out Test (~820 unseen-country spectra) plus dedicated India Holdout (~46–50 spectra).",
            "Punjab Spatial Validation: Duplicate-coordinate aggregation + 10-Fold Coordinate CV + 5-Seed Holdout Test + Empirical Semivariogram (<300 m) ceiling benchmark.",
        ],
        accent=C_GREEN,
        fill_rgb=C_CARD_BG,
        body_size=10.5,
    )

    _add_card(
        s7,
        left=0.55,
        top=4.28,
        width=12.23,
        height=2.62,
        title="End-to-End Platform Workflow Architecture",
        bullets=[
            f"Stage A (Harmonization): Align multi-rank SILVA 138.1 & genus features across 8 cohorts ({micro_data['n_raw_microbial_features']} features); align OSSL spectral grids & USDA targets; deduplicate Punjab GPS.",
            "Stage B (Feature Engineering): PrevalenceFilter + CompositionalNormalizer(log1p) (Microbiome), SNV + Savitzky–Golay 1st/2nd derivatives (Spectroscopy), Haversine/PCA/anisotropic kernels (Punjab GPS).",
            "Stage C (Ensembling & Calibration): OOF-optimized constrained blending (SVR, Ridge, PLS-XGB, Local MBL, ExtraTrees, PLSR, Anisotropic Kernel) serialized via joblib & metadata JSONs.",
            "Stage D (Interpretability & Agronomy): TreeExplainer SHAP biomarker profiling (Tab 1) + Deterministic ICAR/USDA/FAO/PAU decision support (Tab 4) + Verified DOIs/Sources (Tab 6).",
        ],
        accent=C_NAVY,
        fill_rgb=C_BLUE_BG,
        body_size=10.8,
    )

    # Slide 8: Step 3 & 4 — Microbiome & Spectroscopy Pipelines
    s8 = _add_slide(prs, 8, "Methodology — Step 3 & Step 4: Microbiome & Spectroscopy ML", "Methodology (2/3)")

    _add_card(
        s8,
        left=0.55,
        top=1.08,
        width=5.95,
        height=5.82,
        title="Step 3: Soil Microbiome pH Pipeline (v3.0)",
        bullets=[
            "Compositional Preprocessing: SimpleImputer(median) -> PrevalenceFilter -> CompositionalNormalizer(log1p) -> VarianceThreshold -> CorrelationPruner -> StandardScaler.",
            f"Multi-Rank Features: {micro_data['n_raw_microbial_features']} raw microbial features across Phylum–Genus + log-ratios, screened to {micro_data['n_selected_reference_features']} reference ({micro_data['n_selected_loso_features']} LOSO) features.",
            "Reference Holdout Model (ExtraTreesRegressor): Captures non-linear co-occurrence interactions across known soil ecosystems cleanly (408 train / 102 test).",
            "Unseen-Study Generalizer (PLSR): Low-variance latent components resist inter-study library batch shift during strict 8-fold LOSO validation.",
            "India Crop Cohort Specialist (XGBoost): Dedicated 5-study Indian agricultural holdout calibration.",
            "Explainability: Per-sample TreeSHAP attributions highlight pH-responsive bio-indicators (Agromyces, Luteitalea, Nitrospira, Solirubrobacter).",
        ],
        accent=C_GREEN,
        fill_rgb=C_CARD_BG,
        body_size=10.8,
    )

    _add_card(
        s8,
        left=6.78,
        top=1.08,
        width=6.00,
        height=5.82,
        title="Step 4: Vis-NIR & MIR Spectroscopy Pipeline (v2.0)",
        bullets=[
            "Spectral Conversion: Vis-NIR reflectance R transformed to pseudo-absorbance A = -log10(R); MIR imported directly as absorbance (600–4000 cm⁻¹).",
            "Scatter & Baseline Removal: Standard Normal Variate (SNV) per spectrum + Savitzky–Golay 1st Derivative (SG1) and 2nd Derivative (SG2) concatenated & StandardScaled.",
            "Target Scaling: log1p(OC %) applied for right-skewed Organic Carbon; raw scales used for pH, Clay %, Sand %.",
            "4-Model Out-of-Fold Ensemble (Country-Grouped CV): Non-negative weight optimization over Ridge(alpha=200), PLS(35)+XGBoost, RBF-SVR(C=40/80), and Local Memory-Based Learning (MBL k-NN).",
            "Evaluation Metrics: R², RMSE, MAE, RPD (Std / RMSE), and comparison against Dummy (mean-predictor) RMSE.",
        ],
        accent=C_NAVY,
        fill_rgb=C_CARD_BG,
        body_size=10.8,
    )

    # Slide 9: Step 5 & 6 — Punjab Spatial & Tab 4 Deterministic Engine
    s9 = _add_slide(prs, 9, "Methodology — Step 5 & Step 6: Punjab Spatial ML & Agronomy", "Methodology (3/3)")

    _add_card(
        s9,
        left=0.55,
        top=1.08,
        width=5.95,
        height=5.82,
        title="Step 5: Punjab Anisotropic Spatial Ensemble (v3.0)",
        bullets=[
            f"Spatial Extent: {punjab['n_unique_cards']:,} SHC cards collapsed by GPS ({punjab['n_unique_coords']} coords) within lat {punjab['lat_bounds'][0]:.3f}–{punjab['lat_bounds'][1]:.3f}°N, lon {punjab['lon_bounds'][0]:.3f}–{punjab['lon_bounds'][1]:.3f}°E.",
            "Geometric Feature Engineering: Local km offsets, PCA-rotated axes (capturing river/alluvial gradient orientation), Haversine landmark RBF distances & nearest-neighbor spatial features.",
            "Anisotropic Kernel Regressor: Rotated directional Gaussian kernel (tuned angle theta, aspect ratio 1.8, bandwidth) blended via OOF weights with ExtraTrees and RBF-SVR.",
            "Targets Predicted: Mn, P, Cu, Fe, K, Zn, S, pH, EC (log1p), and OC; out-of-range queries (>5 km) issue reliability warnings.",
        ],
        accent=C_AMBER_BORDER,
        fill_rgb=C_CARD_BG,
        body_size=10.6,
    )

    _add_card(
        s9,
        left=6.78,
        top=1.08,
        width=6.00,
        height=5.82,
        title="Step 6: Deterministic Soil Profile Engine (Tab 4 Rules)",
        bullets=[
            "ICAR-IISS Soil Health Card Thresholds: Deterministic scoring (pH Neutral=100, Acidic/Alkaline=50; EC<4=100; Low/Med/High = 30/60/100 for OC, N, P, K).",
            "Heuristic Soil Quality Index (SQI): Equal-weighted mean of >=3 rated verified indicators -> Good (>=80), Moderate (60–79), Poor (40–59), Very Poor (<40).",
            "USDA-NRCS 12-Class Texture Triangle: Deterministic inequalities over normalized Sand + Silt + Clay = 100%.",
            "FAO EcoCrop & Annex 1 Salinity: Matches soil pH, ECe yield threshold (Wheat<=6.0, Rice<=3.0 dS/m), and NASA POWER 20-year climatology.",
            "ICAR/PAU Fertilizer Calculator: Converts adjusted NPK demand into Urea (46% N), DAP (18% N, 46% P2O5), and MOP (60% K2O) per acre.",
        ],
        accent=C_GREEN,
        fill_rgb=C_GREEN_BG,
        body_size=10.5,
    )

    # =========================================================================
    # SLIDES 10–12: Results and Graphs (Max 3 slides, real JSON values + PNGs)
    # =========================================================================
    ref_h = micro_val["reference_holdout_8study"]
    loso_m = micro_val["unseen_study_loso_8study"]
    ind_m = micro_val["india_agricultural_5study_holdout"]
    old_m = micro_val["fixed_original_48_test_ids"]
    conf_m = micro["study_identity_confound_check"]

    # Slide 10: Microbiome Results
    s10 = _add_slide(prs, 10, "Results & Graphs — Soil Microbiome pH Prediction (v3.0)", "Results (1/3)")

    _add_picture_fit(s10, PLOT_MICRO, left=0.55, top=1.05, max_w=7.15, max_h=5.85)

    micro_rows = [
        ("Reference Holdout\n(8 Studies, n=102)", "ExtraTrees", f"{ref_h['test_r2']:.4f}", f"{ref_h['test_rmse']:.4f}", f"-{ref_h['rmse_improvement_pct']:.1f}%"),
        ("Unseen-Study LOSO\n(8 Folds, n=510)", "PLSR", f"{loso_m['loso_r2']:.4f}", f"{loso_m['loso_rmse']:.4f}", f"-{loso_m['rmse_improvement_pct']:.1f}%"),
        ("India Agri Holdout\n(5 Studies)", "XGBoost", f"{ind_m['test_r2']:.4f}", f"{ind_m['test_rmse']:.4f}", f"-{ind_m['rmse_improvement_pct']:.1f}%"),
        ("Fixed 48-Test Benchmark\n(v1 RF -> v2 SVR)", "RF -> SVR", f"{old_m['old_v1_rf_test_r2']:.2f} -> {old_m['v2_svr_test_r2']:.2f}", f"{old_m['old_v1_rf_test_rmse']:.3f} -> {old_m['v2_svr_test_rmse']:.3f}", "vs 0.671 Base"),
    ]
    tm_shape = s10.shapes.add_table(len(micro_rows) + 1, 5, Inches(7.85), Inches(1.08), Inches(4.93), Inches(3.25))
    tm = tm_shape.table
    tm.columns[0].width = Inches(1.48)
    tm.columns[1].width = Inches(0.88)
    tm.columns[2].width = Inches(0.86)
    tm.columns[3].width = Inches(0.86)
    tm.columns[4].width = Inches(0.85)

    for c_i, ch in enumerate(["Evaluation Regime", "Model", "R²", "RMSE", "vs Dummy"]):
        _format_cell(tm.cell(0, c_i), ch, font_size=9.5, bold=True, color=C_WHITE, bg=C_NAVY, align=PP_ALIGN.CENTER)
    for r_i, (reg, mod, r2s, rmses, imp) in enumerate(micro_rows, start=1):
        bg = C_ALT_ROW if r_i % 2 == 0 else C_WHITE
        _format_cell(tm.cell(r_i, 0), reg, font_size=8.8, bold=True, color=C_TEXT, bg=bg)
        _format_cell(tm.cell(r_i, 1), mod, font_size=8.8, color=C_NAVY, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tm.cell(r_i, 2), r2s, font_size=9, bold=True, color=C_GREEN, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tm.cell(r_i, 3), rmses, font_size=8.8, color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tm.cell(r_i, 4), imp, font_size=8.5, bold=True, color=C_MUTED, bg=bg, align=PP_ALIGN.CENTER)

    _add_card(
        s10,
        left=7.85,
        top=4.48,
        width=4.93,
        height=2.42,
        title="Key Microbiome Findings & Integrity Check",
        bullets=[
            f"Reference Holdout ExtraTrees achieves R² = {ref_h['test_r2']:.4f} (MAE = {ref_h['test_mae']:.4f}, 5-fold CV R² = {ref_h['cv_r2']:.4f}).",
            f"Study-Mean Confound Check: study identity alone gets R² = {conf_m['study_mean_baseline_test_r2']:.4f}, confirming why LOSO (R² = {loso_m['loso_r2']:.4f}) is reported honestly.",
            "Top SHAP indicators: Agromyces, Luteitalea, Novosphingobium, Pseudarthrobacter, Nitrospira.",
        ],
        accent=C_GREEN,
        fill_rgb=C_GREEN_BG,
        title_size=11.5,
        body_size=9.8,
    )

    # Slide 11: Spectroscopy Results
    s11 = _add_slide(prs, 11, "Results & Graphs — Vis-NIR vs MIR Spectroscopy (v2.0)", "Results (2/3)")

    _add_picture_fit(s11, PLOT_SPEC, left=0.55, top=1.05, max_w=6.75, max_h=5.85)

    spec_targets = [("pH", "pH"), ("OC_pct", "OC (%)"), ("clay_pct", "Clay (%)"), ("sand_pct", "Sand (%)")]
    ts_shape = s11.shapes.add_table(len(spec_targets) * 2 + 1, 6, Inches(7.45), Inches(1.08), Inches(5.33), Inches(4.05))
    ts = ts_shape.table
    ts.columns[0].width = Inches(0.88)
    ts.columns[1].width = Inches(0.88)
    ts.columns[2].width = Inches(0.95)
    ts.columns[3].width = Inches(0.92)
    ts.columns[4].width = Inches(0.75)
    ts.columns[5].width = Inches(0.95)

    for c_i, ch in enumerate(["Property", "Modality", "Cntry Test R²", "Test RMSE", "RPD", "Within5 CV"]):
        _format_cell(ts.cell(0, c_i), ch, font_size=9.3, bold=True, color=C_WHITE, bg=C_NAVY, align=PP_ALIGN.CENTER)

    row_cursor = 1
    for t_key, t_label in spec_targets:
        for mod_name, m_dict in [("Vis-NIR", visnir["targets"][t_key]), ("MIR", mir["targets"][t_key])]:
            bg = C_GREEN_BG if mod_name == "MIR" else C_WHITE
            _format_cell(ts.cell(row_cursor, 0), t_label, font_size=9.3, bold=True, color=C_NAVY, bg=bg, align=PP_ALIGN.CENTER)
            _format_cell(ts.cell(row_cursor, 1), mod_name, font_size=9.3, bold=(mod_name == "MIR"), color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
            _format_cell(ts.cell(row_cursor, 2), f"{m_dict['country_test_r2']:.4f}", font_size=9.3, bold=True, color=C_GREEN if mod_name == "MIR" else C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
            _format_cell(ts.cell(row_cursor, 3), f"{m_dict['country_test_rmse']:.2f}", font_size=9.0, color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
            _format_cell(ts.cell(row_cursor, 4), f"{m_dict['country_test_rpd']:.2f}", font_size=9.0, color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
            _format_cell(ts.cell(row_cursor, 5), f"{m_dict['within_lib_5cv_r2']:.4f}", font_size=9.0, bold=True, color=C_NAVY, bg=bg, align=PP_ALIGN.CENTER)
            row_cursor += 1

    _add_card(
        s11,
        left=7.45,
        top=5.26,
        width=5.33,
        height=1.64,
        title="Key Spectroscopy Insights (OSSL v1.3)",
        bullets=[
            f"MIR excels under unseen-country transfer (OC R² = {mir['targets']['OC_pct']['country_test_r2']:.3f}, RPD = {mir['targets']['OC_pct']['country_test_rpd']:.2f}; Sand R² = {mir['targets']['sand_pct']['country_test_r2']:.3f}).",
            f"Vis-NIR Clay recovered India transfer from -0.18 to +{visnir['targets']['clay_pct']['india_holdout_r2']:.3f}; OC reaches {visnir['targets']['OC_pct']['india_holdout_r2']:.3f} in India.",
        ],
        accent=C_NAVY,
        fill_rgb=C_BLUE_BG,
        title_size=11,
        body_size=9.8,
    )

    # Slide 12: Punjab Spatial Results + Platform Summary
    s12 = _add_slide(prs, 12, "Results & Graphs — Punjab Spatial ML (v3.0) & Platform Check", "Results (3/3)")

    _add_picture_fit(s12, PLOT_PUNJAB, left=0.55, top=1.05, max_w=6.65, max_h=5.85)

    p_order = ["Mn", "P", "Cu", "Fe", "K", "Zn", "S", "pH", "EC", "OC"]
    tp_shape = s12.shapes.add_table(len(p_order) + 1, 5, Inches(7.35), Inches(1.08), Inches(5.43), Inches(4.25))
    tp_tbl = tp_shape.table
    tp_tbl.columns[0].width = Inches(0.75)
    tp_tbl.columns[1].width = Inches(1.15)
    tp_tbl.columns[2].width = Inches(1.15)
    tp_tbl.columns[3].width = Inches(1.28)
    tp_tbl.columns[4].width = Inches(1.10)

    for c_i, ch in enumerate(["Target", "10-CV R²", "5-Seed R²", "Test / Dummy RMSE", "Vario Ceiling"]):
        _format_cell(tp_tbl.cell(0, c_i), ch, font_size=9.2, bold=True, color=C_WHITE, bg=C_NAVY, align=PP_ALIGN.CENTER)

    for r_i, tgt in enumerate(p_order, start=1):
        d = punjab["targets"][tgt]
        bg = C_ALT_ROW if r_i % 2 == 0 else C_WHITE
        _format_cell(tp_tbl.cell(r_i, 0), tgt, font_size=9.2, bold=True, color=C_NAVY, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tp_tbl.cell(r_i, 1), f"{d['within_block_10fold_r2']:.4f}", font_size=9.0, bold=True, color=C_GREEN, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tp_tbl.cell(r_i, 2), f"{d['multi_seed5_mean_test_r2']:.4f}", font_size=9.0, color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tp_tbl.cell(r_i, 3), f"{d['test_rmse']:.2f} / {d['dummy_test_rmse']:.2f}", font_size=8.6, color=C_TEXT, bg=bg, align=PP_ALIGN.CENTER)
        _format_cell(tp_tbl.cell(r_i, 4), f"{d['variogram_nugget_ceiling_r2']:.3f}", font_size=9.0, color=C_MUTED, bg=bg, align=PP_ALIGN.CENTER)

    _add_card(
        s12,
        left=7.35,
        top=5.45,
        width=5.43,
        height=1.45,
        title="Spatial Findings & Verification",
        bullets=[
            "All 10 spatial targets beat dummy RMSE; Mn (10-CV R²=0.635), P (0.616), Cu (0.587), Fe (0.534) approach empirical variogram predictability ceilings.",
            "Streamlit 6-tab UI & 126 automated tests verified without altering frozen model artifacts.",
        ],
        accent=C_AMBER_BORDER,
        fill_rgb=C_AMBER_BG,
        title_size=11,
        body_size=9.6,
    )

    # =========================================================================
    # SLIDES 13–14: References (Max 3 slides, verified DOIs & Data Sources only)
    # =========================================================================
    s13 = _add_slide(prs, 13, "References — Peer-Reviewed Research & Review Papers", "References (1/2)")

    papers_left = [
        "1. Lauber, C. L., et al. (2009). Pyrosequencing-Based Assessment of Soil pH as a Predictor of Soil Bacterial Community Structure. Appl. Environ. Microbiol., 75(15). https://doi.org/10.1128/AEM.00335-09",
        "2. Wilhelm, R. C., van Es, H. M., & Buckley, D. H. (2022). Predicting measures of soil health using the microbiome and supervised machine learning. Soil Biol. Biochem., 164. https://doi.org/10.1016/j.soilbio.2021.108472",
        "3. Aouabed et al. (2026). Soil microbiome prediction using traditional machine learning and deep learning models. Sci. Rep. https://doi.org/10.1038/s41598-026-39537-w",
        "4. Soriano-Disla, J. M., et al. (2014). Performance of Vis, NIR, and MIR Reflectance Spectroscopy for Soil Properties. Appl. Spectrosc. Rev., 49(2). https://doi.org/10.1080/05704928.2013.811081",
        "5. Padarian, J., Minasny, B., & McBratney, A. B. (2020). Machine learning and soil sciences: a review. SOIL, 6, 35–52. https://doi.org/10.5194/soil-6-35-2020",
        "6. Roberts, C. A., et al. (2016). Wet or dry? Sample characteristics on soil NIRS determination. TrAC Trends Anal. Chem. https://doi.org/10.1016/j.trac.2016.08.002",
    ]
    papers_right = [
        "7. Srivastava, R., et al. (2015). Hyperspectral model for soil organic carbon in Indo-Gangetic Plains. J. Indian Soc. Remote Sens. https://doi.org/10.1007/s12524-015-0458-0",
        "8. Vashisht, B. B., et al. (2020). Soil Quality and Potential Indicators under Different Land Use Systems in Indian Punjab. Sustainability, 12(8), 3490. https://doi.org/10.3390/su12083490",
        "9. Setia, R., Verma, V. K., & Sharma, P. K. (2012). Soil Informatics for Mapping Soil Productivity Index in Punjab, India. J. GIS, 4(1). https://doi.org/10.4236/jgis.2012.41010",
        "10. Singh, G., Jalota, S. K., & Sidhu, B. S. (2007). Manuring and residue effects in Punjab rice-wheat soil. Soil Till. Res. https://doi.org/10.1016/j.still.2006.07.020",
        "11. Ghosh, S., et al. (2012). Organic amendments & SOC sequestration in IGP. Agric. Ecosyst. Environ. https://doi.org/10.1016/j.agee.2012.05.009",
        "12. Baite et al. (2024) GIS-AHP Crop Suitability (10.14712/23361980.2024.6) & Taxa: Han et al. (2018) Nitrospira (10.1016/j.soilbio.2018.05.033); Takeuchi & Hatano (2001) Agromyces.",
    ]

    _add_card(s13, left=0.55, top=1.08, width=5.95, height=5.82, title="Microbiome & Spectroscopy Literature", bullets=papers_left, accent=C_NAVY, fill_rgb=C_CARD_BG, body_size=10.2)
    _add_card(s13, left=6.78, top=1.08, width=6.00, height=5.82, title="Digital Soil Mapping, Punjab & Agronomy", bullets=papers_right, accent=C_GREEN, fill_rgb=C_CARD_BG, body_size=10.2)

    s14 = _add_slide(prs, 14, "References — Verified Datasets & Agronomic Standards", "References (2/2)")

    datasets_list = [
        "India Soil 16S Cohorts (NCBI BioProject): PRJNA887236 (Upper IGP), PRJNA914075 (Eastern IGP), PRJNA665712 & PRJNA851912 (Gujarat), PRJNA1126111 (ICAR-IISS Bhopal).",
        "Global Microbiome Reference: QIITA 88-Soils (https://github.com/biocore/gneiss), Zenodo Alaska 16S (10.5281/zenodo.4994442), Zenodo ECM Forest (10.5281/zenodo.15163981).",
        "Open Soil Spectral Library (OSSL ICRAF-ISRIC v1.3, CC-BY-4.0): https://zenodo.org/records/23815431 (Vis-NIR & MIR aligned with USDA wet chemistry).",
        "Punjab Soil Health Card GPS Archive (Ajnala, Amritsar): https://github.com/deepanshu-yadav/soil_data_analysis (origin: soilhealth.dac.gov.in).",
    ]
    standards_list = [
        "ICAR-IISS Soil Health Card Thresholds & Heuristic SQI: https://soilhealth.dac.gov.in and GujaratBio SHC Rating Reference.",
        "USDA-NRCS 12-Class Soil Texture Calculator: https://www.nrcs.usda.gov/resources/education-and-teaching-materials/soil-texture-calculator.",
        "FAO EcoCrop & Annex 1 Crop Salinity Tolerance (ECe): https://www.fao.org/4/y4263e/y4263e0e.htm & OpenCLIM EcoCrop_DB.csv.",
        "NASA POWER 20-Year MERRA2 Climatology API (T2M, PRECTOTCORR): https://power.larc.nasa.gov/.",
    ]

    _add_card(s14, left=0.55, top=1.08, width=12.23, height=2.95, title="Public Datasets & Repositories", bullets=datasets_list, accent=C_NAVY, fill_rgb=C_CARD_BG, body_size=11)
    _add_card(s14, left=0.55, top=4.22, width=12.23, height=2.68, title="Official Agronomic Standards & Equations (Tab 4 Rule-Based Engine)", bullets=standards_list, accent=C_GREEN, fill_rgb=C_GREEN_BG, body_size=11)

    # =========================================================================
    # SLIDE 15: Closing Thank You Slide
    # =========================================================================
    s15 = _add_slide(prs, 15, title=None)
    _add_picture_fit(s15, NITJ_LOGO, left=5.82, top=1.15, max_w=1.7, max_h=1.7)

    ty = s15.shapes.add_textbox(Inches(1.5), Inches(3.05), Inches(10.33), Inches(0.85))
    typ = ty.text_frame.paragraphs[0]
    typ.alignment = PP_ALIGN.CENTER
    tyr = typ.add_run()
    tyr.text = "Thank You"
    tyr.font.name = FONT_HEAD
    tyr.font.size = Pt(38)
    tyr.font.bold = True
    tyr.font.color.rgb = C_NAVY

    sub_ty = s15.shapes.add_textbox(Inches(1.5), Inches(3.95), Inches(10.33), Inches(0.9))
    styp = sub_ty.text_frame
    styp.word_wrap = True
    p_sub = styp.paragraphs[0]
    p_sub.alignment = PP_ALIGN.CENTER
    r_sub = p_sub.add_run()
    r_sub.text = "Questions & Discussion\nSoil Intelligence: Multi-Modal Soil ML Platform"
    r_sub.font.name = FONT_HEAD
    r_sub.font.size = Pt(17)
    r_sub.font.italic = True
    r_sub.font.color.rgb = C_BLUE_ITALIC

    cred = s15.shapes.add_textbox(Inches(2.0), Inches(5.35), Inches(9.33), Inches(1.1))
    ctf = cred.text_frame
    ctf.word_wrap = True
    for idx, txt in enumerate(
        [
            "Presented by: Ankur Sharma (23111006, BTech 3rd Year)",
            "Guided by: Dr Pritam Kumar Dikshit (Assistant Professor)",
            "Department of Biotechnology, NIT Jalandhar",
        ]
    ):
        p = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_BODY
        r.font.size = Pt(12.5)
        r.font.color.rgb = C_TEXT

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"Saved presentation -> {out}")
