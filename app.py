"""
Telecom Customer Churn Prediction - Streamlit application.

The preprocessing and modelling workflow follows the accompanying Jupyter notebook:
- Merge customer, internet-service, and churn tables on customerID.
- Map selected Yes/No fields to 1/0.
- One-hot encode categorical service and account fields.
- Convert TotalCharges to numeric and remove invalid rows.
- Remove the same redundant dummy variables used in the notebook.
- Split data (70/30, random_state=12), select 15 features using RFE,
  and fit a binomial GLM (logistic regression).
- Use the notebook's final probability threshold of 0.33.

Upload the three source CSV files in the sidebar to train the model.
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

THRESHOLD = 0.33
RANDOM_STATE = 12
TEST_SIZE = 0.30
RFE_FEATURES = 15

BINARY_COLUMNS = [
    "Partner", "Dependents", "PaperlessBilling", "Churn", "PhoneService"
]
DUMMY_COLUMNS_1 = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]
DUMMY_COLUMNS_2 = ["InternetService", "Contract", "PaymentMethod", "gender"]
REDUNDANT_DUMMIES = [
    "MultipleLines_No phone service",
    "OnlineSecurity_No internet service",
    "OnlineBackup_No internet service",
    "DeviceProtection_No internet service",
    "TechSupport_No internet service",
    "StreamingTV_No internet service",
    "StreamingMovies_No internet service",
]
COLLINEAR_COLUMNS = [
    "MultipleLines_No", "OnlineSecurity_No", "OnlineBackup_No",
    "DeviceProtection_No", "TechSupport_No", "StreamingTV_No",
    "StreamingMovies_No",
]
FINAL_NOTEBOOK_DROPS = [
    "SeniorCitizen", "PaymentMethod_Credit card (automatic)"
]

RAW_CATEGORICAL_FIELDS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ],
}


def merge_source_tables(customer_file, internet_file, churn_file) -> pd.DataFrame:
    """Merge the three notebook source tables using customerID."""
    customer = pd.read_csv(customer_file)
    internet = pd.read_csv(internet_file)
    churn = pd.read_csv(churn_file)

    for name, frame in [
        ("customer_data", customer),
        ("internet_data", internet),
        ("churn_data", churn),
    ]:
        if "customerID" not in frame.columns:
            raise ValueError(f"{name}.csv must contain a 'customerID' column.")

    merged = customer.merge(internet, on="customerID")
    merged = merged.merge(churn, on="customerID")

    if "Churn" not in merged.columns:
        raise ValueError("The merged data must contain a 'Churn' target column.")
    return merged


def engineer_features(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply the notebook's binary mapping, dummy encoding and column removals."""
    data = raw.copy()

    if "Churn" not in data.columns:
        raise ValueError("The training data must contain the Churn column.")

    # Match the notebook's Yes/No mapping.
    for column in BINARY_COLUMNS:
        if column in data.columns:
            data[column] = data[column].map({"Yes": 1, "No": 0})

    y = data.pop("Churn")
    y = y.map({"Yes": 1, "No": 0}) if y.dtype == "object" else pd.to_numeric(y, errors="coerce")

    data = data.drop(columns=["customerID"], errors="ignore")

    # Match the two groups of get_dummies operations in the notebook.
    available_1 = [c for c in DUMMY_COLUMNS_1 if c in data.columns]
    available_2 = [c for c in DUMMY_COLUMNS_2 if c in data.columns]

    dummy_1 = pd.get_dummies(data[available_1], dtype=int)
    dummy_1 = dummy_1.drop(columns=REDUNDANT_DUMMIES, errors="ignore")
    dummy_2 = pd.get_dummies(data[available_2], drop_first=True, dtype=int)

    numeric_data = data.drop(columns=available_1 + available_2, errors="ignore")
    X = pd.concat([numeric_data, dummy_1, dummy_2], axis=1)

    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    valid = y.notna() & X.notna().all(axis=1)
    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    # Remove the same redundant dummy columns as the notebook.
    X = X.drop(columns=COLLINEAR_COLUMNS, errors="ignore")
    return X.astype(float), y


def train_churn_model(raw: pd.DataFrame) -> Dict:
    X, y = engineer_features(raw)

    if y.nunique() != 2:
        raise ValueError("The Churn column must contain both Yes and No classes.")
    if len(X) < 50:
        raise ValueError("Not enough valid records remain after preprocessing.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    selector_model = LogisticRegression(max_iter=2000, solver="liblinear")
    selector = RFE(selector_model, n_features_to_select=min(RFE_FEATURES, X_train.shape[1]))
    selector.fit(X_train, y_train)
    selected_columns = list(X_train.columns[selector.support_])

    # The notebook subsequently removed these two fields before its final GLM,
    # when present in the selected feature set.
    final_columns = [c for c in selected_columns if c not in FINAL_NOTEBOOK_DROPS]
    if not final_columns:
        raise ValueError("Feature selection produced no features for the final model.")

    glm = sm.GLM(
        y_train,
        X_train[final_columns],
        family=sm.families.Binomial(),
    ).fit()

    test_probabilities = np.asarray(glm.predict(X_test[final_columns]))
    train_probabilities = np.asarray(glm.predict(X_train[final_columns]))
    test_predictions = (test_probabilities >= THRESHOLD).astype(int)
    train_predictions = (train_probabilities >= THRESHOLD).astype(int)

    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    fpr, tpr, roc_thresholds = roc_curve(y_test, test_probabilities)

    metrics = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "specificity": cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0,
        "auc": roc_auc_score(y_test, test_probabilities),
        "confusion_matrix": cm,
        "report": classification_report(
            y_test, test_predictions, target_names=["No Churn", "Churn"],
            output_dict=True, zero_division=0
        ),
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
    }

    return {
        "model": glm,
        "X_columns": list(X.columns),
        "selected_columns": selected_columns,
        "final_columns": final_columns,
        "metrics": metrics,
        "raw_data": raw,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_probabilities": train_probabilities,
        "test_probabilities": test_probabilities,
        "test_predictions": test_predictions,
        "threshold": THRESHOLD,
    }


def prepare_single_customer(values: dict, model_info: Dict) -> pd.DataFrame:
    """Transform one raw customer record and align it to the training columns."""
    row = pd.DataFrame([values])
    # A placeholder target is needed only to reuse the feature-engineering logic.
    row["Churn"] = "No"
    X, _ = engineer_features(row)
    X = X.reindex(columns=model_info["X_columns"], fill_value=0)
    return X[model_info["final_columns"]].astype(float)


def show_metric(label: str, value: float, format_string: str = "{:.1%}") -> None:
    st.metric(label, format_string.format(value))


# ------------------------------- Interface ---------------------------------

st.title("📡 Telecom Customer Churn Intelligence")
st.markdown(
    "An interactive **customer churn prediction** application built from the "
    "data preparation and logistic-regression workflow in the original notebook."
)

with st.sidebar:
    st.header("Data")
    st.write("Upload the three CSV files used in the original project.")
    customer_upload = st.file_uploader("customer_data.csv", type="csv", key="customer")
    internet_upload = st.file_uploader("internet_data.csv", type="csv", key="internet")
    churn_upload = st.file_uploader("churn_data.csv", type="csv", key="churn")
    st.divider()
    st.caption(f"Classification threshold: **{THRESHOLD:.2f}**")
    st.caption("Train/test split: 70% / 30%")
    st.caption(f"Random state: {RANDOM_STATE}")

if not all([customer_upload, internet_upload, churn_upload]):
    st.info("Upload all three CSV files in the sidebar to build the model and explore the dashboard.")
    st.markdown(
        """
        **Expected source tables**
        - `customer_data.csv`
        - `internet_data.csv`
        - `churn_data.csv`

        Each file must include `customerID`. The merged data must include the
        `Churn` target column.
        """
    )
    st.stop()

try:
    with st.spinner("Merging data and training the churn model..."):
        raw_data = merge_source_tables(customer_upload, internet_upload, churn_upload)
        model_info = train_churn_model(raw_data)
    st.success("Data loaded and model trained.")
except Exception as exc:
    st.error(f"Could not train the model: {exc}")
    st.stop()

metrics = model_info["metrics"]
tab_overview, tab_model, tab_predict, tab_data = st.tabs(
    ["Overview", "Model Performance", "Predict Churn", "Data Explorer"]
)

with tab_overview:
    st.subheader("Portfolio overview")
    total_customers = len(model_info["y"])
    churn_count = int(model_info["y"].sum())
    non_churn_count = total_customers - churn_count

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{total_customers:,}")
    c2.metric("Churned customers", f"{churn_count:,}")
    c3.metric("Churn rate", f"{churn_count / total_customers:.1%}")
    c4.metric("Features selected", len(model_info["final_columns"]))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Churn distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            [non_churn_count, churn_count],
            labels=["No Churn", "Churn"],
            autopct="%1.1f%%",
            startangle=90,
        )
        ax.axis("equal")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("#### Churn by contract")
        if "Contract" in raw_data.columns:
            contract_view = (
                raw_data.assign(ChurnFlag=raw_data["Churn"].map({"Yes": 1, "No": 0}))
                .groupby("Contract", dropna=False)["ChurnFlag"]
                .mean()
                .sort_values(ascending=False)
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            contract_view.plot(kind="bar", ax=ax)
            ax.set_ylabel("Churn rate")
            ax.set_xlabel("")
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=20)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Contract column is not available in the uploaded data.")

    st.markdown("#### Model approach")
    st.write(
        "The app reproduces the notebook's feature engineering, RFE feature "
        "selection and binomial GLM. Model performance below is measured on "
        "the held-out test set rather than the training set."
    )

with tab_model:
    st.subheader("Held-out test performance")
    st.caption(f"All classification metrics use a probability cutoff of {THRESHOLD:.2f}.")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall / Sensitivity", f"{metrics['recall']:.1%}")
    m4.metric("Specificity", f"{metrics['specificity']:.1%}")
    m5.metric("ROC-AUC", f"{metrics['auc']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"], ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("#### ROC curve")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(metrics["fpr"], metrics["tpr"], label=f"AUC = {metrics['auc']:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Classification report")
    report_df = pd.DataFrame(metrics["report"]).T
    st.dataframe(report_df.round(3), use_container_width=True)

    st.markdown("#### Features used by the final model")
    st.write(", ".join(model_info["final_columns"]))

    st.markdown("#### Threshold trade-off")
    thresholds = np.arange(0.05, 0.96, 0.05)
    rows = []
    for cutoff in thresholds:
        pred = (model_info["test_probabilities"] >= cutoff).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            model_info["y_test"], pred, labels=[0, 1]
        ).ravel()
        rows.append({
            "Threshold": cutoff,
            "Accuracy": accuracy_score(model_info["y_test"], pred),
            "Sensitivity": tp / (tp + fn) if (tp + fn) else 0,
            "Specificity": tn / (tn + fp) if (tn + fp) else 0,
        })
    threshold_df = pd.DataFrame(rows).set_index("Threshold")
    st.line_chart(threshold_df)
    st.dataframe(threshold_df.style.format("{:.1%}"), use_container_width=True)

with tab_predict:
    st.subheader("Predict churn for an individual customer")
    st.write("Enter customer attributes to estimate the probability of churn.")
    raw = model_info["raw_data"]

    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)
        customer_values = {}

        def category_options(field):
            if field in raw.columns:
                observed = raw[field].dropna().astype(str).unique().tolist()
                preferred = RAW_CATEGORICAL_FIELDS.get(field, [])
                return [v for v in preferred if v in observed] + [
                    v for v in observed if v not in preferred
                ]
            return RAW_CATEGORICAL_FIELDS.get(field, [])

        with col1:
            customer_values["gender"] = st.selectbox("Gender", category_options("gender"))
            customer_values["SeniorCitizen"] = st.selectbox("Senior citizen", [0, 1])
            customer_values["Partner"] = st.selectbox("Partner", category_options("Partner"))
            customer_values["Dependents"] = st.selectbox("Dependents", category_options("Dependents"))
            customer_values["tenure"] = st.number_input("Tenure (months)", 0, 100, 12)
            customer_values["PhoneService"] = st.selectbox("Phone service", category_options("PhoneService"))
        with col2:
            for field, label in [
                ("MultipleLines", "Multiple lines"),
                ("InternetService", "Internet service"),
                ("OnlineSecurity", "Online security"),
                ("OnlineBackup", "Online backup"),
                ("DeviceProtection", "Device protection"),
                ("TechSupport", "Tech support"),
            ]:
                customer_values[field] = st.selectbox(label, category_options(field))
        with col3:
            for field, label in [
                ("StreamingTV", "Streaming TV"),
                ("StreamingMovies", "Streaming movies"),
                ("Contract", "Contract"),
                ("PaperlessBilling", "Paperless billing"),
                ("PaymentMethod", "Payment method"),
            ]:
                customer_values[field] = st.selectbox(label, category_options(field))
            customer_values["MonthlyCharges"] = st.number_input(
                "Monthly charges", min_value=0.0, value=float(raw["MonthlyCharges"].median()), step=1.0
            )
            customer_values["TotalCharges"] = st.number_input(
                "Total charges", min_value=0.0, value=float(pd.to_numeric(raw["TotalCharges"], errors="coerce").median()), step=10.0
            )

        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        try:
            customer_features = prepare_single_customer(customer_values, model_info)
            probability = float(model_info["model"].predict(customer_features).iloc[0])
            prediction = "Likely to churn" if probability >= THRESHOLD else "Unlikely to churn"

            st.divider()
            result_col1, result_col2 = st.columns(2)
            result_col1.metric("Predicted churn probability", f"{probability:.1%}")
            result_col2.metric("Model classification", prediction)
            st.progress(min(max(probability, 0.0), 1.0))
            if probability >= THRESHOLD:
                st.warning("This customer is classified as at risk of churn.")
            else:
                st.success("This customer is classified as less likely to churn.")
            st.caption(
                f"Classification rule: churn when predicted probability ≥ {THRESHOLD:.2f}."
            )
        except Exception as exc:
            st.error(f"Could not generate a prediction: {exc}")

with tab_data:
    st.subheader("Merged customer data")
    st.write("Preview of the merged source data before feature engineering.")
    st.dataframe(raw_data.head(100), use_container_width=True)
    st.caption(f"{raw_data.shape[0]:,} rows × {raw_data.shape[1]:,} columns")
    st.download_button(
        "Download merged dataset",
        data=raw_data.to_csv(index=False).encode("utf-8"),
        file_name="telecom_churn_merged.csv",
        mime="text/csv",
    )
