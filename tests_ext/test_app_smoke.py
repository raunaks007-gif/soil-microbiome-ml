"""Headless Streamlit AppTest smoke & dynamic-reading tests for redesigned 5-tab app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "app.py"


def test_app_renders_five_tabs_and_interactive_runs():
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run(timeout=45)
    assert len(at.exception) == 0

    # Expect Tabs 1-5 content rendered cleanly
    headers = [h.value for h in at.header]
    assert any("Soil Microbiome Model" in h for h in headers)
    assert any("Soil Spectroscopy Model" in h for h in headers)
    assert any("Punjab Soil ML Mapping" in h for h in headers)
    assert any("Compute Soil Profile" in h for h in headers)
    assert any("Model Performance" in h for h in headers)

    # Trigger Tab 4 manual soil profile computation (fast deterministic path)
    next(b for b in at.button if b.key == "prof_run_btn").click()
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert any("heuristic" in i.value.lower() for i in at.info)

    # Trigger Tab 3 Punjab Spatial Mapping quick run
    next(b for b in at.button if b.key == "map_run_btn").click()
    at.run(timeout=45)
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) >= 4


def test_app_reads_research_metrics_dynamically_p9():
    """Verify app/app.py reads results/tables CSVs dynamically rather than hard-coding."""
    src = APP_PATH.read_text(encoding="utf-8")
    assert "model_comparison.csv" in src
    assert "permutation_test.csv" in src
    assert "permanova_results.csv" in src
    assert "verdict.txt" in src
    for banned_hardcode in ["0.592", "0.673", "0.3493", "0.0864", "0.0647"]:
        assert banned_hardcode not in src
