"""Reusable Plotly visualization builders for the 5-tab Soil Intelligence dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "primary": "#1B4332",
    "accent": "#2D6A4F",
    "warn": "#D97706",
    "danger": "#B91C1C",
    "muted": "#64748B",
}

_READABLE_TARGETS = {
    "pH": "Soil pH",
    "ph_class": "pH Class",
    "OC": "Organic Carbon (%)",
    "OC_pct": "Organic Carbon (%)",
    "EC": "Salinity EC (dS/m)",
    "clay_pct": "Clay (%)",
    "sand_pct": "Sand (%)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "S": "Sulphur (S)",
    "Zn": "Zinc (Zn)",
    "Fe": "Iron (Fe)",
    "Mn": "Manganese (Mn)",
    "Cu": "Copper (Cu)",
}


def format_readable_label(text: Any, max_len: int = 44) -> str:
    """Turn dense code/model identifiers into cleanly spaced human-readable axis labels."""
    s = str(text or "").strip()
    if s in _READABLE_TARGETS:
        return _READABLE_TARGETS[s]
    s = s.replace("_", " ").replace("+", " + ").replace("(", " (").replace("  ", " ").strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def _apply_clean_axes(
    fig: go.Figure,
    x_title: str = "",
    y_title: str = "",
    height: int = 380,
    left_margin: int = 65,
    bottom_margin: int = 60,
) -> go.Figure:
    """Apply generous word spacing, automargin, and readable typography to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=left_margin, r=28, t=58, b=bottom_margin),
        font=dict(size=12),
        title=dict(font=dict(size=15), y=0.96),
        xaxis=dict(title=dict(text=x_title, standoff=16), automargin=True, tickfont=dict(size=11)),
        yaxis=dict(title=dict(text=y_title, standoff=14), automargin=True, tickfont=dict(size=11)),
    )
    return fig


def plot_actual_vs_predicted(
    y_true: Any,
    y_pred: Any,
    title: str = "Actual vs Predicted",
    unit: str = "",
) -> go.Figure:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    fig = go.Figure()
    if len(yt) == 0:
        fig.update_layout(title=title, height=340)
        return fig
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    err = yp - yt
    fig.add_trace(
        go.Scatter(
            x=yt,
            y=yp,
            mode="markers",
            name="Untouched Test Samples",
            customdata=err,
            hovertemplate="Observed: %{x:.3f}<br>Predicted: %{y:.3f}<br>Error: %{customdata:+.3f}<extra></extra>",
            marker=dict(size=7, opacity=0.72, color=PALETTE["accent"], line=dict(width=0.6, color="white")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="1:1 Ideal Line",
            line=dict(color=PALETTE["warn"], dash="dash", width=2),
        )
    )
    sfx = f" ({unit})" if unit else ""
    _apply_clean_axes(fig, x_title=f"Observed Soil Value{sfx}", y_title=f"Predicted Soil Value{sfx}", height=390)
    fig.update_layout(title=title, hovermode="closest", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def plot_residuals(
    y_true: Any,
    y_pred: Any,
    title: str = "Residual Plot (Predicted - Observed)",
) -> go.Figure:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    res = yp[mask] - yt[mask]
    fig = go.Figure()
    if len(res) == 0:
        fig.update_layout(title=title, height=340)
        return fig
    fig.add_trace(
        go.Scatter(
            x=yp[mask],
            y=res,
            mode="markers",
            name="Residuals",
            customdata=yt[mask],
            hovertemplate="Observed: %{customdata:.3f}<br>Predicted: %{x:.3f}<br>Error: %{y:+.3f}<extra></extra>",
            marker=dict(size=7, opacity=0.7, color=PALETTE["primary"]),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["danger"])
    _apply_clean_axes(fig, x_title="Predicted Soil Value", y_title="Prediction Error (Predicted - Observed)", height=390)
    fig.update_layout(title=title, hovermode="closest")
    return fig


def plot_feature_importance(
    imp_df: pd.DataFrame,
    x_col: str = "importance",
    y_col: str = "feature",
    title: str = "Top Feature Importance",
    top_n: int = 15,
) -> go.Figure:
    if imp_df is None or imp_df.empty:
        return go.Figure().update_layout(title=title, height=340)
    sub = imp_df.head(top_n).iloc[::-1].copy()
    sub["_label"] = sub[y_col].map(lambda v: format_readable_label(v, max_len=36))
    fig = px.bar(
        sub,
        x=x_col,
        y="_label",
        orientation="h",
        title=title,
        color_discrete_sequence=[PALETTE["accent"]],
        hover_data={y_col: True, x_col: ":.4f", "_label": False},
    )
    fig.update_traces(texttemplate="%{x:.3f}", textposition="outside")
    _apply_clean_axes(
        fig,
        x_title="Mean |SHAP Impact| / Relative Importance",
        y_title="",
        height=max(380, 26 * len(sub) + 110),
        left_margin=160,
        bottom_margin=55,
    )
    fig.update_layout(bargap=0.28)
    return fig


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    title: str = "Confusion Matrix (Untouched Test)",
) -> go.Figure:
    arr = np.asarray(cm, dtype=int)
    if arr.size == 0:
        return go.Figure().update_layout(title=title, height=340)
    fig = px.imshow(
        arr,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Greens",
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        title=title,
    )
    fig.update_layout(template="plotly_white", height=360, margin=dict(l=45, r=20, t=45, b=45))
    return fig


def plot_spectral_curves(
    wavelengths: list[float],
    X_raw: np.ndarray,
    X_prep: np.ndarray,
    title: str = "Raw vs Preprocessed Spectral Curves (Training Sample Subset)",
) -> go.Figure:
    wl = np.asarray(wavelengths, dtype=float)
    fig = go.Figure()
    n_show = min(8, len(X_raw))
    for i in range(n_show):
        fig.add_trace(
            go.Scatter(
                x=wl,
                y=X_raw[i],
                mode="lines",
                line=dict(width=1.1, color="rgba(100,116,139,0.55)"),
                name="Raw Spectra" if i == 0 else None,
                showlegend=(i == 0),
                legendgroup="raw",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wl,
                y=X_prep[i],
                mode="lines",
                line=dict(width=1.2, color="rgba(27,67,50,0.75)"),
                name="Preprocessed Spectra" if i == 0 else None,
                showlegend=(i == 0),
                legendgroup="prep",
                yaxis="y2",
            )
        )
    fig.update_layout(
        title=title,
        xaxis=dict(
            title=dict(text="Wavelength / Wavenumber", standoff=14),
            rangeslider=dict(visible=True, thickness=0.06),
            automargin=True,
        ),
        yaxis=dict(title=dict(text="Raw Signal", standoff=12), automargin=True),
        yaxis2=dict(title=dict(text="Preprocessed Signal", standoff=12), overlaying="y", side="right", automargin=True),
        template="plotly_white",
        hovermode="x unified",
        height=420,
        margin=dict(l=55, r=65, t=55, b=55),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def plot_wavelength_importance(
    wl_df: pd.DataFrame,
    title: str = "Spectral Band Sensitivity Profile",
) -> go.Figure:
    if wl_df is None or wl_df.empty:
        return go.Figure().update_layout(title=title, height=340)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wl_df["wavelength"],
            y=wl_df["importance"],
            mode="lines",
            fill="tozeroy",
            line=dict(color=PALETTE["accent"], width=1.8),
            name="Band Importance",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Wavelength / Wavenumber",
        yaxis_title="Relative Weight / Correlation",
        template="plotly_white",
        height=340,
        margin=dict(l=45, r=20, t=45, b=45),
    )
    return fig


def plot_spatial_soil_map(
    observed_df: pd.DataFrame,
    predicted_test_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    target_label: str,
    show_interpolated: bool = True,
    show_missing_regions: bool = True,
    show_predicted_test: bool = True,
    recommended_samples_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Interactive OpenStreetMap Plotly scatter_map with clear point provenance."""
    fig = go.Figure()

    if show_missing_regions and grid_df is not None and not grid_df.empty:
        miss = grid_df[grid_df["point_type"] == "Missing data region"]
        if not miss.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=miss["latitude"],
                    lon=miss["longitude"],
                    mode="markers",
                    marker=dict(size=9, color="#CBD5E1", opacity=0.45),
                    name="Missing data region (> footprint limit)",
                    text=[
                        f"Missing data region<br>Nearest sample: {d:.1f} km (unreliable extrapolation)"
                        for d in miss["nearest_obs_km"]
                    ],
                    hoverinfo="text",
                )
            )

    if show_interpolated and grid_df is not None and not grid_df.empty:
        interp = grid_df[grid_df["point_type"] == "Interpolated region"].dropna(subset=["predicted_value"])
        if not interp.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=interp["latitude"],
                    lon=interp["longitude"],
                    mode="markers",
                    marker=dict(
                        size=10,
                        color=interp["predicted_value"],
                        colorscale="YlGnBu",
                        opacity=0.52,
                        showscale=True,
                        colorbar=dict(title=target_label, len=0.7),
                    ),
                    name="Interpolated region",
                    text=[
                        f"Interpolated {target_label}: {v:.2f}<br>Nearest obs: {d:.2f} km | ±{s:.2f}"
                        for v, d, s in zip(interp["predicted_value"], interp["nearest_obs_km"], interp["uncertainty_std"])
                    ],
                    hoverinfo="text",
                )
            )

    if observed_df is not None and not observed_df.empty:
        fig.add_trace(
            go.Scattermap(
                lat=observed_df["latitude"],
                lon=observed_df["longitude"],
                mode="markers",
                marker=dict(size=7, color="#15803D", opacity=0.85),
                name="Observed sample (Train)",
                text=[
                    f"Observed {target_label}: {v:.2f}" + (f"<br>Village: {vil}" if vil else "")
                    for v, vil in zip(
                        observed_df["value"],
                        observed_df["village"] if "village" in observed_df.columns else [""] * len(observed_df),
                    )
                ],
                hoverinfo="text",
            )
        )

    if show_predicted_test and predicted_test_df is not None and not predicted_test_df.empty:
        fig.add_trace(
            go.Scattermap(
                lat=predicted_test_df["latitude"],
                lon=predicted_test_df["longitude"],
                mode="markers",
                marker=dict(size=8, color="#D97706", opacity=0.92),
                name="Predicted location (Untouched Test)",
                text=[
                    f"Test Pred {target_label}: {yp:.2f} (Obs: {yt:.2f})<br>Err: {r:+.2f}"
                    for yp, yt, r in zip(
                        predicted_test_df["y_pred"],
                        predicted_test_df["y_true"],
                        predicted_test_df["residual"],
                    )
                ],
                hoverinfo="text",
            )
        )

    if recommended_samples_df is not None and not recommended_samples_df.empty:
        fig.add_trace(
            go.Scattermap(
                lat=recommended_samples_df["latitude"],
                lon=recommended_samples_df["longitude"],
                mode="markers",
                marker=dict(size=12, color="#DC2626", opacity=0.95),
                name="Suggested Next Wet-Lab Sample",
                text=[
                    f"Priority #{rk}: Sample Here Next<br>{rs}<br>Uncertainty ±{u:.2f}"
                    for rk, rs, u in zip(
                        recommended_samples_df["priority_rank"],
                        recommended_samples_df["reason"],
                        recommended_samples_df["uncertainty_std"],
                    )
                ],
                hoverinfo="text",
            )
        )

    all_lats = pd.concat([observed_df["latitude"], predicted_test_df["latitude"]]).dropna()
    all_lons = pd.concat([observed_df["longitude"], predicted_test_df["longitude"]]).dropna()
    center_lat = float(all_lats.mean()) if not all_lats.empty else 31.3
    center_lon = float(all_lons.mean()) if not all_lons.empty else 75.4

    fig.update_layout(
        map=dict(style="open-street-map", center=dict(lat=center_lat, lon=center_lon), zoom=9.5),
        margin=dict(l=10, r=10, t=40, b=10),
        height=520,
        title=f"Spatial Distribution — {target_label}",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def plot_soil_radar(radar_df: pd.DataFrame, title: str = "Soil Profile Balance (Rule-Based 0-100 Axes)") -> go.Figure:
    if radar_df is None or radar_df.empty:
        return go.Figure().update_layout(title=title, height=340)
    axes = radar_df["axis"].tolist()
    scores = radar_df["score"].tolist()
    raws = radar_df["raw"].tolist() if "raw" in radar_df.columns else [str(s) for s in scores]
    fig = go.Figure(
        data=go.Scatterpolar(
            r=scores + [scores[0]],
            theta=axes + [axes[0]],
            text=[f"{a}: {r} (Score {s}/100)" for a, r, s in zip(axes, raws, scores)]
            + [f"{axes[0]}: {raws[0]} (Score {scores[0]}/100)"],
            hoverinfo="text",
            fill="toself",
            line_color=PALETTE["accent"],
            fillcolor="rgba(45,106,79,0.25)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        title=title,
        height=370,
        margin=dict(l=50, r=50, t=58, b=45),
    )
    return fig


def plot_crop_suitability_bars(crop_df: pd.DataFrame, title: str = "FAO Crop Suitability Match (Rule-Based)") -> go.Figure:
    """Interactive horizontal suitability chart for verified FAO EcoCrop / Annex 1 matches."""
    if crop_df is None or crop_df.empty or "Match Score (%)" not in crop_df.columns:
        return go.Figure().update_layout(title=title, height=320)
    sub = crop_df.dropna(subset=["Match Score (%)"]).iloc[::-1].copy()
    if sub.empty:
        return go.Figure().update_layout(title=title, height=320)
    fig = px.bar(
        sub,
        x="Match Score (%)",
        y="Crop",
        color="Suitability",
        orientation="h",
        title=title,
        text="Match Score (%)",
        hover_data={"Season": True, "Limiting Factors": True, "Suitability": True},
        color_discrete_map={"Suitable": "#16A34A", "Moderately Suitable": "#D97706", "Unsuitable": "#DC2626"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    _apply_clean_axes(fig, x_title="Verified Rule-Based Match Score (%)", y_title="", height=max(320, 42 * len(sub) + 110), left_margin=120, bottom_margin=55)
    fig.update_layout(xaxis=dict(range=[0, 112]), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def plot_model_comparison_bars(
    df_comp: pd.DataFrame,
    metric_col: str,
    title: str = "Model Accuracy Comparison",
    max_items: int = 14,
) -> go.Figure:
    """Horizontal grouped bar chart with clean word spacing and informative hover tooltips."""
    if df_comp is None or df_comp.empty or metric_col not in df_comp.columns:
        return go.Figure().update_layout(title=title, height=360)
    sub = df_comp.dropna(subset=[metric_col]).copy()
    if sub.empty:
        return go.Figure().update_layout(title=title, height=360)

    ascending = "rmse" in metric_col.lower() or "mae" in metric_col.lower()
    sub = sub.sort_values(metric_col, ascending=ascending).head(max_items).iloc[::-1]
    sub["axis_label"] = sub.apply(
        lambda r: f"{format_readable_label(r.get('target'), 20)}  —  {format_readable_label(r.get('model_name'), 34)}",
        axis=1,
    )
    metric_pretty = {
        "test_r2": "Untouched Test R² (Higher = Better)",
        "cv_primary": "Cross-Validation R² (Higher = Better)",
        "test_rmse": "Untouched Test RMSE Error (Lower = Better)",
        "test_accuracy": "Classification Accuracy / Balanced Accuracy",
    }.get(metric_col, format_readable_label(metric_col))

    fig = px.bar(
        sub,
        x=metric_col,
        y="axis_label",
        color="stage",
        orientation="h",
        title=title,
        text=metric_col,
        hover_data={
            "module": True,
            "target": True,
            "model_name": True,
            "stage": True,
            "cv_primary": ":.3f" if "cv_primary" in sub.columns else False,
            "test_r2": ":.3f" if "test_r2" in sub.columns else False,
            "test_rmse": ":.3f" if "test_rmse" in sub.columns else False,
            "axis_label": False,
        },
        color_discrete_sequence=["#2D6A4F", "#0284C7", "#D97706", "#7C3AED", "#94A3B8"],
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
    _apply_clean_axes(
        fig,
        x_title=metric_pretty,
        y_title="",
        height=max(400, 38 * len(sub) + 120),
        left_margin=220,
        bottom_margin=65,
    )
    fig.update_layout(
        bargap=0.30,
        legend=dict(title="Model Stage", orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def plot_correlation_heatmap(
    df_num: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    max_cols: int = 16,
) -> go.Figure:
    num = df_num.select_dtypes(include=[np.number]).iloc[:, :max_cols].copy()
    if num.shape[1] < 2:
        return go.Figure().update_layout(title=title, height=360)
    num.columns = [format_readable_label(c, max_len=22) for c in num.columns]
    corr = num.corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title=title,
    )
    _apply_clean_axes(fig, x_title="", y_title="", height=460, left_margin=110, bottom_margin=110)
    fig.update_xaxes(tickangle=-35)
    return fig


def plot_distribution_histogram(
    values: Any,
    title: str = "Distribution",
    x_label: str = "Value",
) -> go.Figure:
    arr = pd.Series(values).dropna()
    if arr.empty:
        return go.Figure().update_layout(title=title, height=320)
    fig = px.histogram(arr, nbins=25, title=title, color_discrete_sequence=[PALETTE["primary"]])
    fig.update_layout(
        template="plotly_white",
        height=330,
        xaxis_title=x_label,
        yaxis_title="Count",
        showlegend=False,
        margin=dict(l=45, r=20, t=45, b=40),
    )
    return fig


def plot_prediction_error_distribution(
    y_true: Any,
    y_pred: Any,
    title: str = "Absolute Prediction Error Distribution (|Pred - Obs|)",
) -> go.Figure:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    abs_err = np.abs(yp[mask] - yt[mask])
    return plot_distribution_histogram(abs_err, title=title, x_label="Absolute Error |Pred - Obs|")


def plot_learning_curve(
    lc_df: pd.DataFrame,
    metric_label: str = "Score (R² / BalAcc)",
    title: str = "Learning Curve (Train vs. Cross-Validation)",
) -> go.Figure:
    if lc_df is None or lc_df.empty:
        return go.Figure().update_layout(title=title, height=340)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=lc_df["train_size"],
            y=lc_df["train_score_mean"],
            mode="lines+markers",
            name="Training Score",
            line=dict(color=PALETTE["accent"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=lc_df["train_size"],
            y=lc_df["val_score_mean"],
            mode="lines+markers",
            name="Grouped Cross-Validation Score",
            line=dict(color=PALETTE["warn"], width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Number of Training Samples",
        yaxis_title=metric_label,
        template="plotly_white",
        height=350,
        margin=dict(l=45, r=20, t=45, b=45),
    )
    return fig


def plot_partial_dependence(
    pdp_df: pd.DataFrame,
    title: str = "Partial Dependence (Average Predicted Effect)",
) -> go.Figure:
    if pdp_df is None or pdp_df.empty:
        return go.Figure().update_layout(title=title, height=330)
    fig = px.line(
        pdp_df,
        x="grid_value",
        y="avg_prediction",
        facet_col="feature",
        facet_col_wrap=3,
        title=title,
        color_discrete_sequence=[PALETTE["primary"]],
    )
    fig.update_xaxes(matches=None)
    fig.update_layout(template="plotly_white", height=320, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def plot_cv_vs_test_comparison(
    df_comp: pd.DataFrame,
    title: str = "Cross-Validation vs. Untouched Test R² (Generalization Check)",
    max_items: int = 14,
) -> go.Figure:
    """Horizontal paired bars comparing CV vs Test R² with clear label spacing."""
    if df_comp is None or df_comp.empty:
        return go.Figure().update_layout(title=title, height=360)
    sub = df_comp.dropna(subset=["cv_primary", "test_r2"]).sort_values("test_r2", ascending=False).head(max_items).iloc[::-1].copy()
    if sub.empty:
        return go.Figure().update_layout(title=title, height=360)
    sub["axis_label"] = sub.apply(
        lambda r: f"{format_readable_label(r.get('target'), 20)}  —  {format_readable_label(r.get('model_name'), 34)}",
        axis=1,
    )
    melted = sub.melt(id_vars=["axis_label"], value_vars=["cv_primary", "test_r2"], var_name="Split", value_name="R2")
    melted["Split"] = melted["Split"].map({"cv_primary": "Cross-Validation R²", "test_r2": "Untouched Test R²"})
    fig = px.bar(
        melted,
        x="R2",
        y="axis_label",
        color="Split",
        barmode="group",
        orientation="h",
        title=title,
        text="R2",
        color_discrete_map={"Cross-Validation R²": "#0284C7", "Untouched Test R²": PALETTE["accent"]},
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    _apply_clean_axes(
        fig,
        x_title="R² Score (Close Bars = Strong Generalization)",
        y_title="",
        height=max(420, 42 * len(sub) + 120),
        left_margin=220,
        bottom_margin=65,
    )
    fig.update_layout(
        bargap=0.28,
        bargroupgap=0.14,
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def plot_generalization_scatter(
    df_comp: pd.DataFrame,
    title: str = "Generalization Map: Cross-Validation R² vs. Untouched Test R²",
) -> go.Figure:
    """Interactive scatter comparing CV vs Test R² across models with 1:1 diagonal."""
    if df_comp is None or df_comp.empty:
        return go.Figure().update_layout(title=title, height=380)
    sub = df_comp.dropna(subset=["cv_primary", "test_r2"]).copy()
    if sub.empty:
        return go.Figure().update_layout(title=title, height=380)
    sub["Target Property"] = sub["target"].map(format_readable_label)
    sub["Sample Count"] = sub.get("n_test", pd.Series(50, index=sub.index)).fillna(50).clip(lower=15)
    fig = px.scatter(
        sub,
        x="cv_primary",
        y="test_r2",
        color="module",
        symbol="Target Property",
        size="Sample Count",
        hover_name="model_name",
        hover_data={"stage": True, "validation_method": True, "test_rmse": ":.3f", "Sample Count": False},
        title=title,
    )
    lo = float(min(sub["cv_primary"].min(), sub["test_r2"].min(), 0.0)) - 0.05
    hi = float(max(sub["cv_primary"].max(), sub["test_r2"].max(), 1.0)) + 0.05
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#64748B", dash="dash", width=1.5))
    _apply_clean_axes(
        fig,
        x_title="Cross-Validation R² (Training Folds)",
        y_title="Untouched Test R² (Holdout Set)",
        height=430,
        left_margin=70,
        bottom_margin=65,
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig
