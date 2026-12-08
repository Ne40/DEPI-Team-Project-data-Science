from pathlib import Path
from functools import lru_cache
import json

import joblib
import numpy as np
import pandas as pd

import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, html, dcc, dash_table
from dash import Input, Output, State

from risk import (
    scenario_features,
    score_rows,
    evaluate,
    SUPPORTED
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = Path(
    r"D:\Make Your own\DEPI-Team-Project-data-Science"
)

BUNDLE_DIR = PROJECT_ROOT / "model" / "ui_bundle"

METADATA_PATH = BUNDLE_DIR / "metadata.json"
MODEL_PATH = BUNDLE_DIR / "model.joblib"
TEST_PATH = BUNDLE_DIR / "test_rows.parquet"

REQUIRED_FILES = [
    METADATA_PATH,
    MODEL_PATH,
    TEST_PATH
]

# Debugging
print("=" * 60)
print("Project Root:", PROJECT_ROOT)
print("Bundle Directory:", BUNDLE_DIR)
print("Directory Exists:", BUNDLE_DIR.exists())

for file in REQUIRED_FILES:
    print(f"{file.name}: {file.is_file()}")

if BUNDLE_DIR.exists():
    print("Actual Files:")
    for file in BUNDLE_DIR.iterdir():
        print(repr(file.name))

print("=" * 60)

# --------------------------------------------------
# Application configuration
# --------------------------------------------------

app = Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        dbc.icons.BOOTSTRAP
    ],
    assets_folder=str(APP_DIR / "assets"),
    suppress_callback_exceptions=True,
    title="Road Risk Lab"
)

server = app.server


# --------------------------------------------------
# Data loaders
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_metadata():
    return json.loads(
        METADATA_PATH.read_text(encoding="utf-8-sig")
    )


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_test_data():
    return pd.read_parquet(TEST_PATH).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_roads():
    return (
        load_test_data()
        .drop_duplicates(["road_number", "count_point_id"])
        .sort_values(["road_number", "count_point_id"])
        .reset_index(drop=True)
    )


def load_report(filename):
    path = BUNDLE_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Missing report: {filename}")

    return pd.read_csv(path)


# --------------------------------------------------
# Reusable UI components
# --------------------------------------------------

def metric_card(title, value, icon="activity", description=""):

    return html.Div(
        [
            html.Div(
                [
                    html.Span(title, className="metric-label"),
                    html.I(className=f"bi bi-{icon} metric-icon")
                ],
                className="metric-header"
            ),

            html.H2(str(value), className="metric-value"),

            html.P(description, className="metric-description")
        ],
        className="metric-card"
    )


def panel(title, content):

    return html.Div(
        [
            html.H4(title, className="panel-title"),
            content
        ],
        className="dashboard-panel"
    )


def page_header(title, description):

    return html.Div(
        [
            html.Div("ROAD RISK LAB / RESEARCH", className="eyebrow"),
            html.H1(title),
            html.P(description)
        ],
        className="page-header"
    )


def table(data):

    frame = data.astype(object).where(data.notna(), None)

    return dash_table.DataTable(
        data=frame.to_dict("records"),

        columns=[
            {"name": column, "id": column}
            for column in frame.columns
        ],

        page_size=10,

        sort_action="native",

        style_table={
            "overflowX": "auto"
        },

        style_header={
            "backgroundColor": "#F5F5F7",
            "fontWeight": "600",
            "border": "none",
            "padding": "15px"
        },

        style_cell={
            "textAlign": "left",
            "padding": "14px",
            "border": "none",
            "fontFamily": "Inter, Arial, sans-serif",
            "fontSize": "13px",
            "maxWidth": "300px",
            "overflow": "hidden",
            "textOverflow": "ellipsis"
        },

        style_data_conditional=[
            {
                "if": {"row_index": "odd"},
                "backgroundColor": "#FAFAFA"
            }
        ]
    )


def chart_style(fig, height=320):

    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font={
            "family": "Inter, Arial",
            "color": "#242424"
        },

        margin={
            "l": 30,
            "r": 25,
            "t": 20,
            "b": 40
        },

        legend={
            "orientation": "h",
            "y": -0.2
        }
    )

    fig.update_xaxes(gridcolor="#EEEEEE")
    fig.update_yaxes(gridcolor="#EEEEEE")

    return fig


def graph(fig):

    return dcc.Graph(
        figure=fig,
        config={"displayModeBar": False}
    )


def error_message(error):

    return dbc.Alert(
        str(error),
        color="danger"
    )


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

navigation = [
    ("Overview", "/", "grid"),
    ("Model comparison", "/models", "bar-chart"),
    ("Risk simulator", "/simulator", "geo-alt"),
    ("Recorded case test", "/test", "flask"),
    ("Evaluation lab", "/evaluation", "sliders"),
    ("Methodology", "/methodology", "book")
]


sidebar = html.Aside(
    [
        html.Div(
            [
                html.Div("rr.", className="brand-logo"),
                html.Div("ROAD RISK LAB", className="brand-name"),
                html.P("Machine Learning Research")
            ],
            className="brand"
        ),

        html.Div("WORKSPACE", className="nav-heading"),

        dbc.Nav(
            [
                dbc.NavLink(
                    [
                        html.I(className=f"bi bi-{icon}"),
                        html.Span(label)
                    ],
                    href=url,
                    active="exact",
                    className="navigation-link"
                )
                for label, url, icon in navigation
            ],
            vertical=True,
            pills=True
        ),

        html.Div(
            [
                html.Div(
                    className="connection-dot"
                ),

                html.Span("Road Risk Prediction")
            ],
            className="sidebar-footer"
        )
    ],

    className="sidebar"
)


# --------------------------------------------------
# Main layout
# --------------------------------------------------

app.layout = html.Div(
    [
        dcc.Location(id="url"),

        sidebar,

        html.Main(
            [
                html.Div(
                    [
                        html.Span("Research workspace"),

                        html.Span(
                            "Experimental model",
                            className="status-label"
                        )
                    ],
                    className="topbar"
                ),

                html.Div(id="page-content"),

                html.Footer(
                    "Research demonstration only. "
                    "Not intended for real-world safety decisions.",
                    className="footer"
                )
            ],

            className="main-content"
        )
    ],

    className="app-shell"
)


# --------------------------------------------------
# Overview page
# --------------------------------------------------

def overview_page():

    meta = load_metadata()

    ranking = load_report("test_ranking.csv")
    policies = load_report("test_thresholds.csv")

    overall = ranking.loc[
        ranking["subset"].eq("all")
    ].iloc[0]

    policy = policies.loc[
        policies["subset"].eq("all")
        & policies["policy"].eq("validation_budget_10%")
    ].iloc[0]

    prevalence = overall["baseline_ap"]

    tnr = (
        policy["accuracy"] - prevalence * policy["recall"]
    ) / (1 - prevalence)

    balanced_accuracy = (
        policy["recall"] + tnr
    ) / 2

    metrics = html.Div(
        [
            metric_card(
                "Test ROC-AUC",
                f"{overall['roc_auc']:.2%}",
                "bullseye",
                "Model discrimination"
            ),

            metric_card(
                "Balanced accuracy",
                f"{balanced_accuracy:.2%}",
                "speedometer2",
                "Both target classes"
            ),

            metric_card(
                "Recall",
                f"{policy['recall']:.2%}",
                "activity",
                "10% validation-budget policy"
            ),

            metric_card(
                "AP Lift",
                f"{overall['ap_lift']:.2f}x",
                "graph-up-arrow",
                "Compared with random ranking"
            )
        ],

        className="metrics-grid"
    )

    # Risk concentration
    top = policies.loc[
        policies["subset"].eq("all")
        & policies["policy"].str.startswith("test_rank_top")
    ].copy()

    top["budget"] = top["policy"].str.replace(
        "test_rank_top_", "", regex=False
    )

    concentration = go.Figure()

    concentration.add_bar(
        x=top["budget"],
        y=top["recall"],
        name="Recorded positives captured",
        marker_color="#171717"
    )

    concentration.add_bar(
        x=top["budget"],
        y=top["alert_fraction"],
        name="Road-hours flagged",
        marker_color="#C6C6CD"
    )

    concentration.update_layout(barmode="group")

    concentration.update_xaxes(
        categoryorder="array",
        categoryarray=["1%", "5%", "10%"]
    )

    concentration.update_yaxes(tickformat=".0%")

    # Model generalization
    generalization = px.bar(
        ranking,
        x="roc_auc",
        y="subset",
        orientation="h",
        color_discrete_sequence=["#292929"]
    )

    generalization.update_xaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    generalization.update_layout(
        xaxis_title=None,
        yaxis_title=None
    )

    return html.Div(
        [
            page_header(
                "Road Risk Overview",
                f"Performance of {meta['model_name']} "
                f"on the {meta['test_year']} test dataset."
            ),

            metrics,

            html.Div(
                [
                    panel(
                        "Risk Concentration",
                        graph(chart_style(concentration))
                    ),

                    panel(
                        "Model Generalization",
                        graph(chart_style(generalization))
                    )
                ],

                className="charts-grid"
            ),

            panel(
                "Detailed Test Results",
                table(ranking.round(6))
            )
        ]
    )


# --------------------------------------------------
# Model comparison page
# --------------------------------------------------

def models_page():

    data = load_report("selection_metrics.csv")

    return html.Div(
        [
            page_header(
                "Model Comparison",
                "Compare the validation performance "
                "of the trained configurations."
            ),

            panel(
                "Evaluation Metric",
                dcc.Dropdown(
                    id="comparison-metric",

                    options=[
                        {"label": "ROC-AUC", "value": "roc_auc"},
                        {"label": "Average Precision", "value": "ap"}
                    ],

                    value="roc_auc",
                    clearable=False
                )
            ),

            panel(
                "Model Performance",
                dcc.Graph(
                    id="comparison-chart",
                    config={"displayModeBar": False}
                )
            ),

            panel(
                "Model Selection Results",
                table(data.round(6))
            )
        ]
    )


@app.callback(
    Output("comparison-chart", "figure"),
    Input("comparison-metric", "value")
)
def update_comparison(metric):

    data = load_report("selection_metrics.csv")

    data = data.sort_values(metric)

    fig = px.bar(
        data,
        x=metric,
        y="model",
        orientation="h",
        text=metric,
        color_discrete_sequence=["#222222"]
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_xaxes(tickformat=".0%")

    fig.update_layout(
        xaxis_title=None,
        yaxis_title=None
    )

    return chart_style(
        fig,
        height=max(400, len(data) * 35)
    )


# --------------------------------------------------
# Risk simulator page
# --------------------------------------------------

def simulator_page():

    roads = load_roads()

    road_names = sorted(
        roads["road_number"].dropna().unique()
    )

    year = int(load_metadata()["test_year"])

    return html.Div(
        [
            page_header(
                "Road Risk Simulator",
                "Estimate relative collision risk "
                "for a road segment and hour."
            ),

            html.Div(
                [
                    panel(
                        "Scenario Configuration",

                        html.Div(
                            [
                                html.Label("Road"),

                                dcc.Dropdown(
                                    id="road-select",
                                    options=road_names,
                                    value=road_names[0],
                                    clearable=False
                                ),

                                html.Label("Road Segment"),

                                dcc.Dropdown(
                                    id="segment-select",
                                    clearable=False
                                ),

                                html.Label("Date"),

                                dcc.DatePickerSingle(
                                    id="prediction-date",
                                    date=f"{year}-06-15",
                                    min_date_allowed=f"{year}-01-01",
                                    max_date_allowed=f"{year}-12-31",
                                    display_format="DD MMM YYYY"
                                ),

                                html.Label("UK Local Time"),

                                dcc.Dropdown(
                                    id="prediction-hour",
                                    clearable=False
                                ),

                                dbc.Button(
                                    "Predict Risk",
                                    id="predict-button",
                                    className="primary-button",
                                    n_clicks=0
                                )
                            ],

                            className="form-fields"
                        )
                    ),

                    panel(
                        "Road Location",
                        dcc.Graph(
                            id="road-map",
                            config={"displayModeBar": False}
                        )
                    )
                ],

                className="simulator-grid"
            ),

            html.Div(id="prediction-results")
        ]
    )


@app.callback(
    Output("segment-select", "options"),
    Output("segment-select", "value"),
    Input("road-select", "value")
)
def update_segments(road_name):

    roads = load_roads()

    ids = roads.loc[
        roads["road_number"].eq(road_name),
        "count_point_id"
    ].tolist()

    options = [
        {
            "label": f"Segment {segment_id}",
            "value": segment_id
        }
        for segment_id in ids
    ]

    return options, ids[0] if ids else None


@app.callback(
    Output("prediction-hour", "options"),
    Output("prediction-hour", "value"),
    Input("prediction-date", "date")
)
def update_hours(day):

    if not day:
        return [], None

    start = pd.Timestamp(day).tz_localize("Europe/London")

    end = (
        pd.Timestamp(day) + pd.Timedelta(days=1)
    ).tz_localize("Europe/London")

    hours = pd.date_range(
        start,
        end,
        freq="h",
        inclusive="left"
    )

    options = [
        {
            "label": hour.strftime("%H:%M %Z (%z)"),
            "value": i
        }
        for i, hour in enumerate(hours)
    ]

    return options, 0


@app.callback(
    Output("road-map", "figure"),
    Input("road-select", "value"),
    Input("segment-select", "value")
)
def update_map(road_name, segment_id):

    roads = load_roads()

    selected = roads.loc[
        roads["road_number"].eq(road_name)
        & roads["count_point_id"].eq(segment_id)
    ]

    if selected.empty:
        return go.Figure()

    fig = px.scatter_map(
        selected,
        lat="latitude",
        lon="longitude",
        hover_name="road_number",
        hover_data=["count_point_id", "link_length_m"],
        zoom=10,
        height=400
    )

    fig.update_traces(
        marker={"size": 15, "color": "#171717"}
    )

    fig.update_layout(
        map_style="open-street-map",
        margin={"l": 0, "r": 0, "t": 0, "b": 0}
    )

    return fig


@app.callback(
    Output("prediction-results", "children"),

    Input("predict-button", "n_clicks"),

    State("road-select", "value"),
    State("segment-select", "value"),
    State("prediction-date", "date"),
    State("prediction-hour", "value"),

    prevent_initial_call=True
)
def predict_risk(n_clicks, road_name, segment_id, day, hour):

    try:

        meta = load_metadata()
        bundle = load_model()
        features = meta["features"]

        unsupported = set(features) - SUPPORTED

        if unsupported:
            raise ValueError(f"Unsupported features: {unsupported}")

        roads = load_roads()

        road = roads.loc[
            roads["road_number"].eq(road_name)
            & roads["count_point_id"].eq(segment_id)
        ].iloc[0]

        start = pd.Timestamp(day).tz_localize("Europe/London")

        end = (
            pd.Timestamp(day) + pd.Timedelta(days=1)
        ).tz_localize("Europe/London")

        hours = pd.date_range(
            start,
            end,
            freq="h",
            inclusive="left"
        )

        X = scenario_features(
            road,
            hours.tz_convert("UTC"),
            features
        )

        raw, calibrated = score_rows(bundle, X, features)

        selected_hour = int(hour)

        rank = 1 + int(
            (raw > raw[selected_hour]).sum()
        )

        metrics = html.Div(
            [
                metric_card(
                    "Relative Risk Score",
                    f"{raw[selected_hour]:.4f}",
                    "activity"
                ),

                metric_card(
                    "Experimental Probability",
                    f"{calibrated[selected_hour]:.4%}",
                    "percent"
                ),

                metric_card(
                    "Daily Risk Rank",
                    f"{rank} / {len(hours)}",
                    "sort-down"
                ),

                metric_card(
                    "Road Length",
                    f"{road['link_length_m']:,.0f} m",
                    "signpost"
                )
            ],

            className="metrics-grid"
        )

        daily = pd.DataFrame({
            "hour": hours.strftime("%H:%M %Z"),
            "score": raw
        })

        fig = px.line(
            daily,
            x="hour",
            y="score",
            markers=True,
            color_discrete_sequence=["#171717"]
        )

        fig.update_layout(
            xaxis_title="Local Time",
            yaxis_title="Relative Risk Score"
        )

        return html.Div(
            [
                metrics,

                panel(
                    "Daily Risk Profile",
                    graph(chart_style(fig))
                ),

                panel(
                    "Model Input Features",
                    table(
                        pd.DataFrame({
                            "Feature": features,
                            "Value": X.iloc[selected_hour].to_numpy()
                        })
                    )
                ),

                html.P(
                    "Experimental estimate using frozen historical "
                    "features and 2025 road attributes.",
                    className="disclaimer"
                )
            ]
        )

    except Exception as error:
        return error_message(error)


# --------------------------------------------------
# Recorded case test page
# --------------------------------------------------

def recorded_test_page():

    meta = load_metadata()

    return html.Div(
        [
            page_header(
                "Recorded Case Testing",
                "Test the trained model using exported "
                "2025 road-hour observations."
            ),

            panel(
                "Test Configuration",

                html.Div(
                    [
                        html.Label("Case Type"),

                        dcc.Dropdown(
                            id="case-type",

                            options=[
                                {
                                    "label": "Recorded positive",
                                    "value": 1
                                },
                                {
                                    "label": "Candidate negative",
                                    "value": 0
                                }
                            ],

                            value=1,
                            clearable=False
                        ),

                        html.Label("Recorded Observation"),

                        dcc.Dropdown(
                            id="case-select",
                            clearable=False
                        ),

                        html.Label("Threshold Policy"),

                        dcc.Dropdown(
                            id="case-policy",
                            options=list(meta["thresholds"]),
                            value="validation_budget_10%",
                            clearable=False
                        ),

                        dbc.Button(
                            "Run Test",
                            id="test-button",
                            className="primary-button",
                            n_clicks=0
                        )
                    ],

                    className="form-fields"
                )
            ),

            html.Div(id="test-results")
        ]
    )


@app.callback(
    Output("case-select", "options"),
    Output("case-select", "value"),
    Input("case-type", "value")
)
def update_cases(target):

    rows = load_test_data()

    subset = rows.loc[rows["target"].eq(target)]

    examples = subset.sample(
        n=min(100, len(subset)),
        random_state=42
    )

    options = [
        {
            "label": (
                f"{row.road_number} | "
                f"{row.count_point_id} | "
                f"{row.hour_utc}"
            ),
            "value": int(index)
        }
        for index, row in examples.iterrows()
    ]

    return options, options[0]["value"] if options else None


@app.callback(
    Output("test-results", "children"),

    Input("test-button", "n_clicks"),

    State("case-select", "value"),
    State("case-policy", "value"),

    prevent_initial_call=True
)
def test_recorded_case(n_clicks, index, policy):

    try:

        meta = load_metadata()
        bundle = load_model()
        rows = load_test_data()

        frame = rows.loc[[index]]

        raw, calibrated = score_rows(
            bundle,
            frame,
            meta["features"]
        )

        threshold = meta["thresholds"][policy]

        prediction = int(raw[0] >= threshold)

        actual = int(frame["target"].iloc[0])

        actual_label = (
            "Recorded positive"
            if actual
            else "Candidate negative"
        )

        difference = abs(
            raw[0] - frame["reference_score"].iloc[0]
        )

        return html.Div(
            [
                html.Div(
                    [
                        metric_card(
                            "Risk Score",
                            f"{raw[0]:.4f}",
                            "activity"
                        ),

                        metric_card(
                            "Experimental Estimate",
                            f"{calibrated[0]:.4%}",
                            "percent"
                        ),

                        metric_card(
                            "Model Prediction",
                            "Alert" if prediction else "No Alert",
                            "bell"
                        ),

                        metric_card(
                            "Recorded Label",
                            actual_label,
                            "database"
                        )
                    ],

                    className="metrics-grid"
                ),

                dbc.Alert(
                    "Prediction matches the recorded label."
                    if prediction == actual
                    else "Prediction differs from the recorded label.",

                    color="success"
                    if prediction == actual
                    else "warning"
                ),

                panel(
                    "Input Features",
                    table(frame[meta["features"]])
                ),

                html.P(
                    f"Difference from Notebook score: {difference:.8f}",
                    className="disclaimer"
                )
            ]
        )

    except Exception as error:
        return error_message(error)


# --------------------------------------------------
# Evaluation lab page
# --------------------------------------------------

def evaluation_page():

    meta = load_metadata()

    return html.Div(
        [
            page_header(
                "Evaluation Lab",
                "Evaluate the model and explore "
                "classification thresholds."
            ),

            panel(
                "Evaluation Configuration",

                html.Div(
                    [
                        html.Label("Dataset"),

                        dcc.Dropdown(
                            id="evaluation-subset",
                            options=[
                                "All",
                                "Seen roads",
                                "Held-out roads"
                            ],
                            value="All",
                            clearable=False
                        ),

                        html.Label("Threshold Policy"),

                        dcc.Dropdown(
                            id="evaluation-policy",
                            options=list(meta["thresholds"]) + ["Custom"],
                            value="validation_budget_10%",
                            clearable=False
                        ),

                        html.Div(
                            [
                                html.Label("Custom Threshold"),

                                dcc.Slider(
                                    id="custom-threshold",
                                    min=0,
                                    max=1,
                                    step=0.001,
                                    value=0.22,

                                    marks={
                                        0: "0",
                                        0.25: "0.25",
                                        0.5: "0.50",
                                        0.75: "0.75",
                                        1: "1"
                                    },

                                    tooltip={
                                        "always_visible": True
                                    }
                                )
                            ],

                            id="custom-threshold-container"
                        ),

                        dbc.Button(
                            "Evaluate Model",
                            id="evaluate-button",
                            className="primary-button",
                            n_clicks=0
                        )
                    ],

                    className="form-fields"
                )
            ),

            dcc.Loading(
                html.Div(id="evaluation-results")
            )
        ]
    )


@app.callback(
    Output("custom-threshold-container", "style"),
    Input("evaluation-policy", "value")
)
def toggle_custom_threshold(policy):

    return {
        "display": "block" if policy == "Custom" else "none"
    }


@app.callback(
    Output("evaluation-results", "children"),

    Input("evaluate-button", "n_clicks"),

    State("evaluation-subset", "value"),
    State("evaluation-policy", "value"),
    State("custom-threshold", "value"),

    prevent_initial_call=True
)
def evaluate_model(n_clicks, subset, policy, custom_threshold):

    try:

        meta = load_metadata()
        bundle = load_model()
        rows = load_test_data()

        if subset != "All":

            rows = rows.loc[
                rows["heldout_road"].eq(
                    subset == "Held-out roads"
                )
            ]

        if rows.empty or rows["target"].nunique() < 2:
            raise ValueError("Evaluation requires both target classes.")

        threshold = (
            custom_threshold
            if policy == "Custom"
            else meta["thresholds"][policy]
        )

        raw, _ = score_rows(
            bundle,
            rows,
            meta["features"]
        )

        stats, matrix = evaluate(
            rows,
            raw,
            threshold
        )

        metric_names = [
            "ROC-AUC",
            "Balanced accuracy",
            "Recall",
            "Precision",
            "Accuracy",
            "Alert fraction"
        ]

        cards = html.Div(
            [
                metric_card(
                    name,
                    f"{stats[name]:.2%}"
                )
                for name in metric_names
            ],

            className="metrics-grid"
        )

        confusion = px.imshow(
            np.asarray(matrix),
            text_auto=True,
            x=["No Alert", "Alert"],
            y=["Candidate Negative", "Recorded Positive"],
            color_continuous_scale=[
                "#F5F5F5",
                "#888888",
                "#171717"
            ],
            aspect="auto"
        )

        confusion.update_layout(
            xaxis_title="Predicted Label",
            yaxis_title="Recorded Label"
        )

        return html.Div(
            [
                cards,

                panel(
                    "Confusion Matrix",
                    graph(chart_style(confusion, height=380))
                ),

                panel(
                    "Detailed Evaluation",
                    table(pd.DataFrame([stats]))
                ),

                html.P(
                    f"Threshold: {threshold:.6f}. "
                    "Metrics are weighted; confusion counts are unweighted. "
                    "Custom thresholds are exploratory.",
                    className="disclaimer"
                )
            ]
        )

    except Exception as error:
        return error_message(error)


# --------------------------------------------------
# Methodology page
# --------------------------------------------------

def methodology_page():

    meta = load_metadata()

    calibration = load_report("test_calibration.csv")
    reliability = load_report("reliability.csv")

    fig = go.Figure()

    fig.add_scatter(
        x=reliability["weighted_predicted"],
        y=reliability["weighted_observed"],
        mode="lines+markers",
        name="Experimental calibration"
    )

    maximum = max(
        reliability["weighted_predicted"].max(),
        reliability["weighted_observed"].max()
    )

    fig.add_scatter(
        x=[0, maximum],
        y=[0, maximum],
        mode="lines",
        name="Ideal calibration",
        line={"dash": "dash", "color": "#AAAAAA"}
    )

    fig.update_layout(
        xaxis_title="Predicted Estimate",
        yaxis_title="Observed Positive Fraction"
    )

    return html.Div(
        [
            page_header(
                "Project Methodology",
                "Road Accident Risk Prediction "
                "Using Machine Learning."
            ),

            html.Div(
                [
                    metric_card("Training", "2021–2023"),
                    metric_card("Validation", "2024"),
                    metric_card("Testing", "2025"),
                    metric_card("Features", len(meta["features"]))
                ],

                className="metrics-grid"
            ),

            panel(
                "Model Features",
                table(
                    pd.DataFrame({
                        "Feature": meta["features"]
                    })
                )
            ),

            panel(
                "Probability Calibration",
                graph(chart_style(fig))
            ),

            panel(
                "Calibration Metrics",
                table(calibration)
            ),

            panel(
                "Research Limitations",

                html.Ul(
                    [
                        html.Li(
                            "Candidate negative labels are unverified."
                        ),

                        html.Li(
                            "Historical features are frozen after 2023."
                        ),

                        html.Li(
                            "No live weather or traffic conditions."
                        ),

                        html.Li(
                            "The simulator uses sampled 2025 road attributes."
                        ),

                        html.Li(
                            "The model predicts collision risk, not injury severity."
                        ),

                        html.Li(
                            "Probabilities are experimental and not safety guarantees."
                        )
                    ]
                )
            )
        ]
    )


# --------------------------------------------------
# Page navigation
# --------------------------------------------------

@app.callback(
    Output("page-content", "children"),
    Input("url", "pathname")
)
def render_page(pathname):

    missing = [
        path.name
        for path in REQUIRED_FILES
        if not path.is_file()
    ]

    if missing:

        return dbc.Alert(
            [
                html.H4("Model connection incomplete"),

                html.P(f"Missing files: {', '.join(missing)}"),

                html.Pre(str(BUNDLE_DIR))
            ],

            color="danger"
        )

    pages = {
        "/": overview_page,
        "/models": models_page,
        "/simulator": simulator_page,
        "/test": recorded_test_page,
        "/evaluation": evaluation_page,
        "/methodology": methodology_page
    }

    try:

        return pages.get(pathname, overview_page)()

    except Exception as error:

        return error_message(error)


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=False,
        host="127.0.0.1",
        port=8050
    )