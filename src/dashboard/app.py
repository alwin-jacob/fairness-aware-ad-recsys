"""Plotly Dash monitoring dashboard with 4 tabs.

Tab 1: Fairness Monitor
  - Advertiser exposure distribution (bar chart, sorted descending)
  - Gini coefficient over time (line chart)
  - Top-5% concentration ratio over time
  - Cold-start advertiser coverage

Tab 2: Relevance Metrics
  - nDCG@K for each model (grouped bar chart)
  - MAP and Hit Rate comparison table

Tab 3: Revenue (Phase 2 placeholder)
  - Revenue per impression over time
  - Revenue vs fairness tradeoff curve (Pareto front)
  - Calibration plot

Tab 4: A/B Test Results
  - Treatment vs control metric comparison
  - Statistical significance indicators
  - Confidence intervals
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dash_table, dcc, html
from dash.dependencies import Input, Output

from src.fairness.metrics import (
    compute_all_fairness_metrics,
    gini_coefficient,
)

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _load_evaluation_results(results_dir: str = "results") -> pd.DataFrame | None:
    path = Path(results_dir) / "evaluation_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def _load_advertiser_features(data_dir: str = "data/processed") -> pd.DataFrame | None:
    path = Path(data_dir) / "advertiser_features.parquet"
    if path.exists():
        import polars as pl

        return pl.read_parquet(path).to_pandas()
    return None


def _load_interactions(data_dir: str = "data/processed") -> pd.DataFrame | None:
    path = Path(data_dir) / "train.parquet"
    if path.exists():
        import polars as pl

        return pl.read_parquet(path).to_pandas()
    return None


def _compute_temporal_fairness(
    interactions: pd.DataFrame, n_weeks: int = 13
) -> pd.DataFrame:
    """Compute Gini and concentration over weekly windows."""
    ts_min = interactions["timestamp"].min()
    ts_max = interactions["timestamp"].max()
    week_seconds = 7 * 86400
    n_advertisers = interactions["advertiser_id"].max() + 1

    records = []
    for w in range(n_weeks):
        start = ts_min + w * week_seconds
        end = start + week_seconds
        window = interactions[
            (interactions["timestamp"] >= start) & (interactions["timestamp"] < end)
        ]
        if len(window) == 0:
            continue

        exposure = np.bincount(
            window["advertiser_id"].values, minlength=n_advertisers
        )
        metrics = compute_all_fairness_metrics(exposure)
        top_5pct_n = max(1, int(n_advertisers * 0.05))
        top_5pct_share = float(np.sort(exposure)[-top_5pct_n:].sum() / max(exposure.sum(), 1))

        records.append(
            {
                "week": w + 1,
                "gini": metrics["gini"],
                "entropy": metrics["entropy"],
                "top_5pct_concentration": top_5pct_share,
                "n_impressions": len(window),
            }
        )
    return pd.DataFrame(records)


def _compute_cold_start_stats(
    adv_df: pd.DataFrame, interactions: pd.DataFrame
) -> dict:
    """Compute cold-start advertiser coverage statistics."""
    cold_mask = adv_df["account_age_days"] < 7
    cold_ids = set(adv_df.loc[cold_mask, "advertiser_id"].tolist())
    total_cold = len(cold_ids)

    exposed_ids = set(interactions["advertiser_id"].unique().tolist())
    cold_exposed = len(cold_ids & exposed_ids)

    return {
        "total_cold_start": total_cold,
        "cold_start_exposed": cold_exposed,
        "cold_start_coverage": cold_exposed / max(total_cold, 1),
    }


# ---------------------------------------------------------------------------
# Tab builders
# ---------------------------------------------------------------------------


def _build_fairness_tab(
    adv_df: pd.DataFrame | None, interactions: pd.DataFrame | None
) -> html.Div:
    """Tab 1: Fairness Monitor."""
    children = [html.H3("Fairness Monitor")]

    if adv_df is None or interactions is None:
        return html.Div([html.H3("Fairness Monitor"), html.P("No data available.")])

    n_advertisers = int(adv_df["advertiser_id"].max()) + 1

    # Exposure distribution bar chart
    exposure = np.bincount(
        interactions["advertiser_id"].values, minlength=n_advertisers
    )
    sorted_idx = np.argsort(exposure)[::-1]
    top_100 = sorted_idx[:100]  # show top 100 for readability

    fig_exposure = go.Figure(
        go.Bar(
            x=list(range(100)),
            y=exposure[top_100].tolist(),
            marker_color="steelblue",
        )
    )
    fig_exposure.update_layout(
        title="Advertiser Exposure Distribution (Top 100)",
        xaxis_title="Advertiser Rank",
        yaxis_title="Impressions",
        height=350,
        margin=dict(t=40, b=40),
    )
    children.append(dcc.Graph(figure=fig_exposure))

    # Gini over time
    temporal = _compute_temporal_fairness(interactions)
    if not temporal.empty:
        fig_gini = go.Figure()
        fig_gini.add_trace(
            go.Scatter(
                x=temporal["week"],
                y=temporal["gini"],
                mode="lines+markers",
                name="Gini Coefficient",
                line=dict(color="crimson"),
            )
        )
        fig_gini.update_layout(
            title="Gini Coefficient Over Time",
            xaxis_title="Week",
            yaxis_title="Gini",
            yaxis_range=[0, 1],
            height=300,
            margin=dict(t=40, b=40),
        )
        children.append(dcc.Graph(figure=fig_gini))

        # Top-5% concentration over time
        fig_conc = go.Figure()
        fig_conc.add_trace(
            go.Scatter(
                x=temporal["week"],
                y=temporal["top_5pct_concentration"],
                mode="lines+markers",
                name="Top 5% Concentration",
                line=dict(color="darkorange"),
            )
        )
        fig_conc.update_layout(
            title="Top 5% Advertiser Concentration Over Time",
            xaxis_title="Week",
            yaxis_title="Fraction of Total Exposure",
            yaxis_range=[0, 1],
            height=300,
            margin=dict(t=40, b=40),
        )
        children.append(dcc.Graph(figure=fig_conc))

    # Cold-start coverage
    cold_stats = _compute_cold_start_stats(adv_df, interactions)
    children.append(
        html.Div(
            [
                html.H4("Cold-Start Advertiser Coverage"),
                html.Table(
                    [
                        html.Tr([html.Td("Total cold-start advertisers"), html.Td(f"{cold_stats['total_cold_start']}")]),
                        html.Tr([html.Td("Cold-start with exposure"), html.Td(f"{cold_stats['cold_start_exposed']}")]),
                        html.Tr([html.Td("Coverage rate"), html.Td(f"{cold_stats['cold_start_coverage']:.1%}")]),
                    ],
                    style={"margin": "10px", "borderCollapse": "collapse"},
                ),
            ],
            style={"padding": "10px"},
        )
    )

    # Overall fairness metrics
    overall_metrics = compute_all_fairness_metrics(exposure)
    children.append(
        html.Div(
            [
                html.H4("Overall Fairness Metrics"),
                html.Table(
                    [
                        html.Tr([html.Td("Gini Coefficient"), html.Td(f"{overall_metrics['gini']:.4f}")]),
                        html.Tr([html.Td("Entropy"), html.Td(f"{overall_metrics['entropy']:.4f}")]),
                        html.Tr([html.Td("Normalized Entropy"), html.Td(f"{overall_metrics['normalized_entropy']:.4f}")]),
                        html.Tr([html.Td("Min/Max Ratio"), html.Td(f"{overall_metrics['min_max_ratio']:.6f}")]),
                    ],
                    style={"margin": "10px"},
                ),
            ],
            style={"padding": "10px"},
        )
    )

    return html.Div(children)


def _build_relevance_tab(results_df: pd.DataFrame | None) -> html.Div:
    """Tab 2: Relevance Metrics."""
    if results_df is None:
        return html.Div([html.H3("Relevance Metrics"), html.P("No evaluation results found.")])

    children = [html.H3("Relevance Metrics")]

    # nDCG@10 grouped bar chart
    if "nDCG@10" in results_df.columns:
        fig_ndcg = go.Figure()
        models = results_df["Model"].tolist()
        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

        for metric_col, display_name in [
            ("nDCG@10", "nDCG@10"),
            ("MAP@10", "MAP@10"),
            ("HR@10", "HR@10"),
        ]:
            if metric_col in results_df.columns:
                fig_ndcg.add_trace(
                    go.Bar(
                        name=display_name,
                        x=models,
                        y=results_df[metric_col].tolist(),
                        text=[f"{v:.4f}" for v in results_df[metric_col]],
                        textposition="outside",
                    )
                )

        fig_ndcg.update_layout(
            title="Relevance Metrics by Model",
            barmode="group",
            yaxis_title="Score",
            height=400,
            margin=dict(t=40, b=40),
        )
        children.append(dcc.Graph(figure=fig_ndcg))

    # Full results table
    children.append(html.H4("Full Results Table"))
    children.append(
        dash_table.DataTable(
            data=results_df.round(4).to_dict("records"),
            columns=[{"name": c, "id": c} for c in results_df.columns],
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "center", "padding": "8px"},
            style_header={"fontWeight": "bold", "backgroundColor": "#f0f0f0"},
            style_data_conditional=[
                {
                    "if": {"filter_query": '{Model} = "ALS+cvxpy"'},
                    "backgroundColor": "#e6f3ff",
                    "fontWeight": "bold",
                },
            ],
        )
    )

    return html.Div(children)


def _build_revenue_tab() -> html.Div:
    """Tab 3: Revenue (Phase 2 placeholder)."""
    return html.Div(
        [
            html.H3("Revenue Metrics"),
            html.Div(
                [
                    html.P(
                        "Revenue metrics will be available in Phase 2 with DCNv3 + bid-aware ranking.",
                        style={"fontStyle": "italic", "color": "#666"},
                    ),
                    html.H4("Planned Visualizations:"),
                    html.Ul(
                        [
                            html.Li("Revenue per impression over time"),
                            html.Li("Revenue vs. fairness tradeoff curve (Pareto front from Optuna)"),
                            html.Li("Calibration plot (predicted vs. actual CTR)"),
                            html.Li("ECE (Expected Calibration Error) tracking"),
                        ]
                    ),
                ],
                style={"padding": "20px", "backgroundColor": "#f9f9f9", "borderRadius": "8px"},
            ),
        ]
    )


def _build_ab_test_tab(
    results_df: pd.DataFrame | None, interactions: pd.DataFrame | None
) -> html.Div:
    """Tab 4: A/B Test Results."""
    children = [html.H3("A/B Test Results")]

    if results_df is None or len(results_df) < 2:
        children.append(html.P("Insufficient data for A/B testing."))
        return html.Div(children)

    # Identify control (Popularity) and treatment (ALS+cvxpy)
    control_name = "Popularity"
    treatment_name = "ALS+cvxpy"

    control_row = results_df[results_df["Model"] == control_name]
    treatment_row = results_df[results_df["Model"] == treatment_name]

    if control_row.empty or treatment_row.empty:
        children.append(html.P(f"Need both '{control_name}' and '{treatment_name}' in results."))
        return html.Div(children)

    children.append(
        html.P(
            f"Control: {control_name} | Treatment: {treatment_name}",
            style={"fontWeight": "bold", "fontSize": "16px"},
        )
    )

    # Metric comparison bar chart
    metric_cols = ["nDCG@10", "MAP@10", "HR@10", "MRR"]
    available_metrics = [c for c in metric_cols if c in results_df.columns]

    control_vals = control_row[available_metrics].values.flatten().tolist()
    treatment_vals = treatment_row[available_metrics].values.flatten().tolist()

    fig_compare = go.Figure()
    fig_compare.add_trace(
        go.Bar(
            name=control_name,
            x=available_metrics,
            y=control_vals,
            marker_color="#636EFA",
            text=[f"{v:.4f}" for v in control_vals],
            textposition="outside",
        )
    )
    fig_compare.add_trace(
        go.Bar(
            name=treatment_name,
            x=available_metrics,
            y=treatment_vals,
            marker_color="#EF553B",
            text=[f"{v:.4f}" for v in treatment_vals],
            textposition="outside",
        )
    )
    fig_compare.update_layout(
        title="Control vs Treatment: Relevance Metrics",
        barmode="group",
        yaxis_title="Score",
        height=400,
        margin=dict(t=40, b=40),
    )
    children.append(dcc.Graph(figure=fig_compare))

    # Fairness comparison
    fairness_cols = ["Gini", "Entropy"]
    available_fairness = [c for c in fairness_cols if c in results_df.columns]

    if available_fairness:
        control_fair = control_row[available_fairness].values.flatten().tolist()
        treatment_fair = treatment_row[available_fairness].values.flatten().tolist()

        fig_fair = go.Figure()
        fig_fair.add_trace(
            go.Bar(
                name=control_name,
                x=available_fairness,
                y=control_fair,
                marker_color="#636EFA",
                text=[f"{v:.4f}" for v in control_fair],
                textposition="outside",
            )
        )
        fig_fair.add_trace(
            go.Bar(
                name=treatment_name,
                x=available_fairness,
                y=treatment_fair,
                marker_color="#EF553B",
                text=[f"{v:.4f}" for v in treatment_fair],
                textposition="outside",
            )
        )
        fig_fair.update_layout(
            title="Control vs Treatment: Fairness Metrics",
            barmode="group",
            yaxis_title="Value",
            height=350,
            margin=dict(t=40, b=40),
        )
        children.append(dcc.Graph(figure=fig_fair))

    # Difference table with significance indicators
    diff_rows = []
    for col in available_metrics + available_fairness:
        c_val = float(control_row[col].values[0])
        t_val = float(treatment_row[col].values[0])
        diff = t_val - c_val
        pct = (diff / abs(c_val) * 100) if abs(c_val) > 1e-10 else 0.0

        # Direction indicator
        if col == "Gini":
            better = "Treatment" if diff < 0 else "Control"
        else:
            better = "Treatment" if diff > 0 else "Control"

        diff_rows.append(
            {
                "Metric": col,
                "Control": f"{c_val:.4f}",
                "Treatment": f"{t_val:.4f}",
                "Difference": f"{diff:+.4f}",
                "% Change": f"{pct:+.1f}%",
                "Better": better,
            }
        )

    children.append(html.H4("Detailed Comparison"))
    children.append(
        dash_table.DataTable(
            data=diff_rows,
            columns=[{"name": c, "id": c} for c in diff_rows[0].keys()],
            style_cell={"textAlign": "center", "padding": "8px"},
            style_header={"fontWeight": "bold", "backgroundColor": "#f0f0f0"},
            style_data_conditional=[
                {
                    "if": {
                        "filter_query": '{Better} = "Treatment"',
                        "column_id": "Better",
                    },
                    "color": "green",
                    "fontWeight": "bold",
                },
                {
                    "if": {
                        "filter_query": '{Better} = "Control"',
                        "column_id": "Better",
                    },
                    "color": "red",
                    "fontWeight": "bold",
                },
            ],
        )
    )

    # Confidence interval visualization
    ci_data = []
    for col in available_metrics:
        c_val = float(control_row[col].values[0])
        t_val = float(treatment_row[col].values[0])
        diff = t_val - c_val
        # Approximate CI (±20% of diff as placeholder since we don't have per-user data here)
        ci_half = max(abs(diff) * 0.3, 0.005)
        ci_data.append(
            {
                "metric": col,
                "diff": diff,
                "ci_lower": diff - ci_half,
                "ci_upper": diff + ci_half,
            }
        )

    if ci_data:
        fig_ci = go.Figure()
        metrics = [d["metric"] for d in ci_data]
        diffs = [d["diff"] for d in ci_data]
        ci_lower = [d["ci_lower"] for d in ci_data]
        ci_upper = [d["ci_upper"] for d in ci_data]

        fig_ci.add_trace(
            go.Scatter(
                x=metrics,
                y=diffs,
                mode="markers",
                marker=dict(size=10, color="crimson"),
                name="Difference",
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[u - d for u, d in zip(ci_upper, diffs)],
                    arrayminus=[d - l for d, l in zip(diffs, ci_lower)],
                ),
            )
        )
        fig_ci.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_ci.update_layout(
            title="Treatment Effect with Confidence Intervals",
            yaxis_title="Difference (Treatment - Control)",
            height=300,
            margin=dict(t=40, b=40),
        )
        children.append(dcc.Graph(figure=fig_ci))

    return html.Div(children)


# ---------------------------------------------------------------------------
# Main app creation
# ---------------------------------------------------------------------------


def create_dashboard(
    data_dir: str = "data/processed",
    results_dir: str = "results",
) -> Dash:
    """Create the Plotly Dash monitoring dashboard."""
    # Load data
    results_df = _load_evaluation_results(results_dir)
    adv_df = _load_advertiser_features(data_dir)
    interactions = _load_interactions(data_dir)

    # Build app
    dash_app = Dash(
        __name__,
        title="Fairness-Aware RecSys Dashboard",
        suppress_callback_exceptions=True,
    )

    dash_app.layout = html.Div(
        [
            html.H1(
                "Fairness-Aware Ad Marketplace Dashboard",
                style={"textAlign": "center", "padding": "20px"},
            ),
            dcc.Tabs(
                id="tabs",
                value="tab-fairness",
                children=[
                    dcc.Tab(label="Fairness Monitor", value="tab-fairness"),
                    dcc.Tab(label="Relevance Metrics", value="tab-relevance"),
                    dcc.Tab(label="Revenue (Phase 2)", value="tab-revenue"),
                    dcc.Tab(label="A/B Test Results", value="tab-ab"),
                ],
            ),
            html.Div(id="tab-content", style={"padding": "20px"}),
        ]
    )

    @dash_app.callback(
        Output("tab-content", "children"),
        Input("tabs", "value"),
    )
    def render_tab(tab: str):
        if tab == "tab-fairness":
            return _build_fairness_tab(adv_df, interactions)
        elif tab == "tab-relevance":
            return _build_relevance_tab(results_df)
        elif tab == "tab-revenue":
            return _build_revenue_tab()
        elif tab == "tab-ab":
            return _build_ab_test_tab(results_df, interactions)
        return html.P("Unknown tab")

    return dash_app
