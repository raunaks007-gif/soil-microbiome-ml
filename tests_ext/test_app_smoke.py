"""Headless Streamlit AppTest smoke & dynamic-reading tests for app/app.py."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "app.py"


def test_app_renders_all_tabs_and_interactive_demos():
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.metric) == 4
    assert len(at.get("plotly_chart")) >= 4

    # Trigger Cohort Sanity Demo in Tab 2
    sanity_btn = next(b for b in at.button if b.key == "btn_sanity_demo")
    sanity_btn.click()
    at.run(timeout=30)
    assert len(at.exception) == 0

    # Trigger OOD Extreme Demo in Tab 2
    ood_btn = next(b for b in at.button if b.key == "btn_ood_demo")
    ood_btn.click()
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert any("OUT OF DISTRIBUTION" in e.value for e in at.error)

    # Trigger Soil Profile & Crop Assessment in Tab 3
    assess_btn = next(b for b in at.button if b.key == "btn_assess_soil")
    assess_btn.click()
    at.run(timeout=30)
    assert len(at.exception) == 0


def test_app_reads_research_metrics_dynamically_p9():
    """Verify app/app.py reads results/tables CSVs rather than hard-coding metrics."""
    src = APP_PATH.read_text(encoding="utf-8")
    assert "model_comparison.csv" in src
    assert "permutation_test.csv" in src
    assert "permanova_results.csv" in src
    assert "verdict.txt" in src
    for banned_hardcode in ["0.592", "0.673", "0.3493", "0.0864", "0.0647"]:
        assert banned_hardcode not in src
