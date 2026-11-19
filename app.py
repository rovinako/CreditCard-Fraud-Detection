
from pathlib import Path
from html import escape
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = DATA / "models"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Isolation Forest": "isolation_forest.joblib",
}

DEFAULT_THRESHOLDS = {
    "Logistic Regression": 0.7441,
    "Random Forest": 0.6265,
    "Isolation Forest": -0.1196,
}


# --------------------------------------------------
# DASHBOARD THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #101722;
    color: #e7edf5;
}

[data-testid="stHeader"] {
    background: #101722 !important;
}

[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    background: #1a2635 !important;
}

[data-testid="stSidebar"] * {
    color: #e7edf5;
}

.block-container {
    padding-top: 2.1rem !important;
    max-width: 1240px;
}

h1, h2, h3 {
    color: #f0f4fa !important;
    letter-spacing: -.025em;
}

p, label,
[data-testid="stCaptionContainer"] {
    color: #a9b7c9;
}

[data-testid="stMetric"] {
    background: #1d2b3b;
    border: 1px solid #34465a;
    border-radius: 10px;
    padding: 18px 20px;
}

[data-testid="stMetricLabel"] {
    color: #a9bfd8;
}

[data-testid="stMetricValue"] {
    color: #f0f4fa;
}

[data-testid="stNumberInput"] input {
    background: #1d2b3b !important;
    color: #f0f4fa !important;
}

[data-testid="stNumberInput"] button {
    background: #26364a !important;
    color: white !important;
}

[data-testid="stExpander"] {
    background: #1d2b3b;
    border-radius: 8px;
}

.stButton > button[kind="primary"] {
    background: #3879c9;
    border-color: #3879c9;
    color: white;
}

.stButton > button[kind="primary"]:hover {
    background: #4b8bda;
    border-color: #4b8bda;
}

hr {
    border-color: #34465a !important;
}

/* Dark-themed validation results table */

.dark-table-wrap {
    overflow-x: auto;
    border: 1px solid #34465a;
    border-radius: 9px;
    background: #172231;
}

.dark-table {
    border-collapse: collapse;
    width: 100%;
    min-width: 1100px;
    font-size: 13px;
}

.dark-table th {
    text-align: left;
    padding: 12px;
    background: #26374a;
    color: #d8e6f7;
    font-weight: 600;
    white-space: nowrap;
    border-bottom: 1px solid #42546a;
}

.dark-table td {
    padding: 11px 12px;
    color: #e1eaf5;
    border-bottom: 1px solid #2b3a4e;
    white-space: nowrap;
}

.dark-table tbody tr:nth-child(even) {
    background: #1c2a3b;
}

.dark-table tbody tr:hover {
    background: #30445c;
}

.dark-table tbody tr:last-child td {
    border-bottom: 0;
}

/* Prediction explanation panels */

.explanation {
    background: #1b2a3b;
    border: 1px solid #34465a;
    padding: 12px 14px;
    border-radius: 8px;
    color: #d6e3f1;
    font-size: 14px;
    line-height: 1.55;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD PROJECT FILES
# --------------------------------------------------

@st.cache_resource
def load_models():
    return {
        name: joblib.load(MODELS / filename)
        for name, filename in MODEL_FILES.items()
    }


@st.cache_data
def load_data():
    with np.load(DATA / "prepared_data.npz") as data:
        return (
            data["X_validation"],
            data["y_validation"]
        )


@st.cache_data
def load_thresholds():

    thresholds = DEFAULT_THRESHOLDS.copy()

    for filename in (
        "model_metadata.json",
        "model_summary.json"
    ):

        path = MODELS / filename

        if not path.exists():
            continue

        try:
            with path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            saved = metadata.get("thresholds", {})

            if isinstance(saved, dict):

                for name in thresholds:
                    if name in saved:
                        thresholds[name] = float(saved[name])

                break

        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError
        ):
            continue

    return thresholds


@st.cache_data
def load_validation_metrics():

    candidates = [
        MODELS / "validation_results.csv",
        DATA / "analysis" / "validation_results.csv",
        DATA / "analysis" / "model_comparison.csv",
    ]

    for path in candidates:
        if path.exists():
            return pd.read_csv(path)

    return None


# --------------------------------------------------
# DARK TABLE FUNCTION
# --------------------------------------------------

def dark_table(frame):

    headings = "".join(
        f"<th>{escape(str(column))}</th>"
        for column in frame.columns
    )

    rows = []

    for record in frame.itertuples(
        index=False,
        name=None
    ):

        cells = []

        for value in record:

            if pd.isna(value):
                display = "—"

            elif isinstance(
                value,
                (float, np.floating)
            ):
                display = f"{value:.4f}"

            else:
                display = str(value)

            cells.append(
                f"<td>{escape(display)}</td>"
            )

        rows.append(
            "<tr>" + "".join(cells) + "</tr>"
        )

    st.markdown(
        '<div class="dark-table-wrap">'
        '<table class="dark-table">'
        '<thead><tr>'
        + headings
        + '</tr></thead><tbody>'
        + "".join(rows)
        + '</tbody></table></div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# GET VALIDATION F1 RESULTS
# --------------------------------------------------

def get_tuned_rows(metrics):

    cols = {
        str(c).strip().lower(): c
        for c in metrics.columns
    }

    if not {
        "model",
        "setting",
        "f1"
    }.issubset(cols):

        return pd.DataFrame()

    model_col = cols["model"]
    setting_col = cols["setting"]
    f1_col = cols["f1"]

    rows = metrics.loc[
        metrics[setting_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("validation f1")
        &
        metrics[model_col].isin(MODEL_FILES)
    ].copy()

    rows[f1_col] = pd.to_numeric(
        rows[f1_col],
        errors="coerce"
    )

    rows = (
        rows
        .dropna(subset=[f1_col])
        .drop_duplicates(
            subset=[model_col],
            keep="last"
        )
    )

    return rows.rename(
        columns={
            model_col: "Model",
            f1_col: "F1"
        }
    )


# --------------------------------------------------
# INITIALIZE MODELS AND DATA
# --------------------------------------------------

try:

    models = load_models()

    X_validation, y_validation = load_data()

    thresholds = load_thresholds()

except Exception as error:

    st.error(
        f"Unable to load project data: {error}"
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("## Fraud Detection")

    st.caption("Machine Learning Dashboard")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Analyze Transaction",
            "Model Performance",
            "About Models"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Dataset: IEEE-CIS")

    st.caption(
        f"Models loaded: {len(models)}"
    )

    st.caption("Evaluation: Validation data")


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

st.title("Credit Card Fraud Detection")

st.caption(
    "Transaction analysis and model comparison"
)

summary_cols = st.columns(3)

summary_cols[0].metric(
    "Validation Transactions",
    f"{len(y_validation):,}"
)

summary_cols[1].metric(
    "Fraud Rate",
    f"{np.mean(y_validation):.2%}"
)

summary_cols[2].metric(
    "Trained Models",
    str(len(models))
)

st.divider()


# --------------------------------------------------
# TRANSACTION ANALYSIS
# --------------------------------------------------

if page == "Analyze Transaction":

    st.header("Transaction Analysis")

    st.caption(
        "Choose a validation transaction and compare "
        "predictions from all three models."
    )

    st.subheader("Select a Transaction")

    methods = [
        "Enter transaction index",
        "Random transaction",
        "Random legitimate transaction",
        "Random fraudulent transaction"
    ]

    method = st.selectbox(
        "Selection method",
        methods
    )

    if "selected_transaction_index" not in st.session_state:

        st.session_state.selected_transaction_index = 0

    if st.session_state.get(
        "last_selection_method"
    ) != method:

        st.session_state.last_selection_method = method

        st.session_state.pop(
            "last_analysis",
            None
        )

    # Manual transaction selection

    if method == "Enter transaction index":

        index = int(
            st.number_input(
                "Transaction index",
                min_value=0,
                max_value=len(X_validation) - 1,
                value=int(
                    st.session_state.selected_transaction_index
                ),
                step=1
            )
        )

        if index != st.session_state.selected_transaction_index:

            st.session_state.selected_transaction_index = index

            st.session_state.pop(
                "last_analysis",
                None
            )

    # Random transaction selection

    else:

        if st.button("Generate Transaction"):

            if method == "Random transaction":

                eligible = np.arange(
                    len(y_validation)
                )

            elif method == "Random legitimate transaction":

                eligible = np.flatnonzero(
                    y_validation == 0
                )

            else:

                eligible = np.flatnonzero(
                    y_validation == 1
                )

            if len(eligible):

                st.session_state.selected_transaction_index = int(
                    np.random.choice(eligible)
                )

                st.session_state.pop(
                    "last_analysis",
                    None
                )

            else:

                st.warning(
                    "No matching transactions found."
                )

        index = st.session_state.selected_transaction_index

        st.info(
            f"Selected transaction index: {index}"
        )

    # Analyze selected transaction

    if st.button(
        "Analyze Transaction",
        type="primary"
    ):

        transaction = X_validation[index].reshape(
            1,
            -1
        )

        actual = int(
            y_validation[index]
        )

        results = []

        for name, model in models.items():

            threshold = thresholds[name]

            if name == "Isolation Forest":

                score = float(
                    -model.decision_function(
                        transaction
                    )[0]
                )

                score_type = "Anomaly score"

                score_display = f"{score:.4f}"

                threshold_display = f"{threshold:.4f}"

                explanation_type = (
                    "anomaly score (not a probability)"
                )

            else:

                score = float(
                    model.predict_proba(
                        transaction
                    )[0, 1]
                )

                score_type = "Fraud probability"

                score_display = f"{score:.2%}"

                threshold_display = f"{threshold:.2%}"

                explanation_type = (
                    "estimated fraud probability"
                )

            predicted_fraud = score >= threshold

            comparison = (
                "meets or exceeds"
                if predicted_fraud
                else "is below"
            )

            explanation = (
                f"The {explanation_type} "
                f"({score_display}) {comparison} "
                f"the decision threshold "
                f"({threshold_display}), so this model "
                f"classifies the transaction as "
                f"{'fraud' if predicted_fraud else 'legitimate'}."
            )

            results.append({
                "Model": name,
                "Score Type": score_type,
                "Score": score_display,
                "Threshold": f"{threshold:.4f}",
                "Prediction": (
                    "Fraud"
                    if predicted_fraud
                    else "Legitimate"
                ),
                "Correct": (
                    "Yes"
                    if int(predicted_fraud) == actual
                    else "No"
                ),
                "Explanation": explanation
            })

        st.session_state.last_analysis = {
            "index": index,
            "actual": actual,
            "results": results
        }

    # Display results

    analysis = st.session_state.get(
        "last_analysis"
    )

    if analysis is not None:

        st.divider()

        st.subheader(
            f"Model Comparison · "
            f"Transaction {analysis['index']}"
        )

        results_df = pd.DataFrame(
            analysis["results"]
        ).drop(
            columns="Explanation"
        )

        dark_table(results_df)

        st.subheader(
            "Individual Model Predictions"
        )

        columns = st.columns(3)

        for column, result in zip(
            columns,
            analysis["results"]
        ):

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"**{result['Model']}**"
                    )

                    st.metric(
                        result["Score Type"],
                        result["Score"]
                    )

                    if result["Prediction"] == "Fraud":

                        st.error(
                            "Potential Fraud",
                            icon="⚠️"
                        )

                    else:

                        st.success(
                            "Legitimate",
                            icon="✅"
                        )

                    st.caption(
                        f"Decision threshold: "
                        f"{result['Threshold']}"
                    )

                    st.markdown(
                        '<div class="explanation">'
                        + escape(result["Explanation"])
                        + '</div>',
                        unsafe_allow_html=True
                    )

        # Reveal actual label

        with st.expander(
            "Reveal actual transaction label"
        ):

            if analysis["actual"] == 1:

                st.warning(
                    "Actual label: Fraudulent"
                )

            else:

                st.info(
                    "Actual label: Legitimate"
                )

            correct_count = sum(
                result["Correct"] == "Yes"
                for result in analysis["results"]
            )

            st.write(
                f"{correct_count} out of 3 models "
                "classified this transaction correctly."
            )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance")

    st.caption(
        "Results are from the validation dataset, "
        "not an independent final test set."
    )

    metrics = load_validation_metrics()

    if metrics is None:

        st.info(
            "No validation_results.csv was found "
            "in data/models or data/analysis."
        )

    else:

        tuned = get_tuned_rows(metrics)

        # Performance summary

        if not tuned.empty:

            st.subheader("Performance Summary")

            best = tuned.loc[
                tuned["F1"].idxmax()
            ]

            best_name = str(
                best["Model"]
            )

            best_f1 = float(
                best["F1"]
            )

            st.success(
                f"Highest validation F1: "
                f"{best_name} ({best_f1:.4f})"
            )

            cols = {
                str(c).strip().lower(): c
                for c in tuned.columns
            }

            precision_col = cols.get(
                "precision"
            )

            recall_col = cols.get(
                "recall"
            )

            if precision_col and recall_col:

                precision = float(
                    best[precision_col]
                )

                recall = float(
                    best[recall_col]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Precision",
                    f"{precision:.2%}"
                )

                c2.metric(
                    "Recall",
                    f"{recall:.2%}"
                )

                c3.metric(
                    "F1 Score",
                    f"{best_f1:.4f}"
                )

            st.markdown(
                "**Precision** tells us how often "
                "fraud alerts are correct. "
                "**Recall** tells us how much of the "
                "actual fraud is detected. "
                "**F1** balances precision and recall. "
                "A higher F1 indicates a better balance "
                "between catching fraud and limiting "
                "false alarms."
            )

            st.caption(
                "Best means highest validation F1, "
                "not necessarily best for every "
                "business cost or goal."
            )

        else:

            st.info(
                "No validation F1 rows were found "
                "for the three trained models."
            )

        # Dark validation table

        st.subheader("Validation Results")

        dark_table(metrics)

        st.caption(
            "Scroll horizontally to view all metrics. "
            "These values come from the saved CSV."
        )

        # F1 score comparison chart

        if not tuned.empty:

            st.subheader(
                "F1 Score Comparison"
            )

            plot = tuned[
                ["Model", "F1"]
            ].sort_values(
                "F1",
                ascending=False
            )

            chart = (
                alt.Chart(plot)
                .mark_bar(
                    color="#5d91d9",
                    cornerRadiusTopLeft=4,
                    cornerRadiusTopRight=4
                )
                .encode(
                    x=alt.X(
                        "Model:N",
                        title=None,
                        sort="-y",
                        axis=alt.Axis(
                            labelAngle=0
                        )
                    ),
                    y=alt.Y(
                        "F1:Q",
                        title="F1 score",
                        scale=alt.Scale(
                            domain=[0, 1]
                        )
                    ),
                    tooltip=[
                        alt.Tooltip(
                            "Model:N"
                        ),
                        alt.Tooltip(
                            "F1:Q",
                            format=".4f"
                        )
                    ]
                )
                .properties(
                    height=320,
                    background="#172231"
                )
                .configure_view(
                    stroke=None
                )
                .configure_axis(
                    labelColor="#bdcadd",
                    titleColor="#bdcadd",
                    gridColor="#314154",
                    domainColor="#53657b",
                    tickColor="#53657b"
                )
            )

            st.altair_chart(
                chart,
                width="stretch",
                theme=None
            )

            st.caption(
                "Validation-selected F1 scores; "
                "these are not final test results."
            )


# --------------------------------------------------
# ABOUT MODELS
# --------------------------------------------------

else:

    st.header("About the Models")

    st.subheader(
        "Logistic Regression"
    )

    st.write(
        "A classifier that estimates the probability "
        "that a transaction is fraudulent."
    )

    st.subheader(
        "Random Forest"
    )

    st.write(
        "An ensemble of decision trees that learns "
        "patterns associated with fraud."
    )

    st.subheader(
        "Isolation Forest"
    )

    st.write(
        "An anomaly detector. Its anomaly score "
        "is not a fraud probability."
    )

    st.info(
        "Models use prepared transaction features "
        "and thresholds selected using validation data."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational machine learning demonstration "
    "using the IEEE-CIS Fraud Detection dataset. "
    "Predictions are not financial advice."
)
