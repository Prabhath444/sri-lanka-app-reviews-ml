import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sri Lanka Digital Services — Complaint & Sentiment Triage",
    page_icon="🇱🇰",
    layout="wide",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sl_app_review_classifier.pkl")
SINHALA_REGEX = re.compile(r"[\u0D80-\u0DFF]")

DEFAULT_APP_SECTORS = {
    "MyDialog": "Telecom",
    "Mobitel Selfcare": "Telecom",
    "MySLT": "Telecom",
    "ComBank Digital": "Banking & FinTech",
    "People's Wave": "Banking & FinTech",
    "FriMi": "Banking & FinTech",
    "HNB Digital": "Banking & FinTech",
    "PickMe": "Transport & Delivery",
    "Helakuru": "Utilities & Local Tech",
    "NWSDB SelfCare": "Utilities & Local Tech",
    "CEBCare": "Utilities & Local Tech",
    "Other Sri Lankan Service": "Unknown",
}

SAMPLE_REVIEWS = [
    (
        "MyDialog (English Complaint)",
        "MyDialog",
        "After the latest update I cannot log in and OTP never arrives! Worst experience, please fix urgently.",
    ),
    (
        "ComBank Digital (Singlish Complaint)",
        "ComBank Digital",
        "App eka wada na, OTP enne na salli transfer karanna ba!! Patta awul.",
    ),
    (
        "CEBCare (Sinhala Complaint)",
        "CEBCare",
        "මේ ඇප් එක වැඩ කරන්නේ නෑ, විදුලි බිල් ගෙවන්න බෑ හැමවෙලේම error එනවා.",
    ),
    (
        "PickMe (English Complaint)",
        "PickMe",
        "Driver cancelled twice after waiting 20 minutes in Colombo traffic and I still got charged a cancellation fee.",
    ),
    (
        "Helakuru (Sinhala Positive)",
        "Helakuru",
        "මේ ඇප් එක ගොඩක් හොඳයි, සිංහල ටයිප් කරන්න හරිම ලේසියි! ස්තූතියි.",
    ),
    (
        "FriMi (English Positive)",
        "FriMi",
        "Super fast QR payments and smooth interface. Easily the best digital banking app in Sri Lanka!",
    ),
]


def clean_review_text(text: str) -> str:
    """Clean text while preserving English, Singlish, and Sinhala Unicode characters."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s\u0D80-\u0DFF]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_features_df(texts: list, app_names: list, sectors: list) -> pd.DataFrame:
    """Construct the exact DataFrame schema expected by the trained ColumnTransformer pipeline."""
    rows = []
    for raw_t, app_n, sec in zip(texts, app_names, sectors):
        raw_str = "" if raw_t is None else str(raw_t)
        clean_t = clean_review_text(raw_str)
        word_cnt = len(clean_t.split()) if clean_t else 0
        excl_cnt = raw_str.count("!")
        quest_cnt = raw_str.count("?")
        upper_cnt = sum(1 for ch in raw_str if ch.isupper())
        alpha_cnt = sum(1 for ch in raw_str if ch.isalpha())
        upper_ratio = upper_cnt / max(alpha_cnt, 1)
        has_si = 1 if SINHALA_REGEX.search(raw_str) else 0

        rows.append({
            "review_clean": clean_t,
            "app_name": app_n,
            "sector": sec,
            "word_count": word_cnt,
            "exclamation_count": excl_cnt,
            "question_count": quest_cnt,
            "uppercase_ratio": upper_ratio,
            "contains_sinhala": has_si,
        })
    return pd.DataFrame(rows)


def classify_triage(p_complaint: float) -> tuple:
    """Map complaint probability to escalation tier, color badge, and recommended action."""
    virtual_stars = round(1.0 + 4.0 * (1.0 - p_complaint), 1)
    if p_complaint >= 0.75:
        return (
            "High-Priority Complaint",
            "error",
            "Escalate immediately to Priority Support (< 2 hrs SLA)",
            virtual_stars,
        )
    if p_complaint >= 0.45:
        return (
            "Moderate / Mixed Feedback",
            "warning",
            "Route to Customer Care queue for manual review (< 12 hrs SLA)",
            virtual_stars,
        )
    return (
        "Satisfied / Positive Feedback",
        "success",
        "Log as positive feedback — no escalation needed",
        virtual_stars,
    )


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)


# ------------------------------------------------------------------
# Main UI Header & Model Loading
# ------------------------------------------------------------------
st.title("Sri Lankan Digital Services — Customer Complaint & Sentiment Triage")
st.markdown(
    "Analyze customer reviews and support messages across **Sri Lankan Telecom, Banking, Transport, and Utility apps** "
    "in **English, Singlish, and Sinhala** to detect complaints, estimate satisfaction scores, and prioritize support responses."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Trained model file `{os.path.basename(MODEL_PATH)}` not found in the application directory. "
        "Please run `02_Sri_Lanka_App_Review_ML_Training.ipynb` and place `sl_app_review_classifier.pkl` alongside `app.py`."
    )
    st.stop()

artifact = load_artifact(MODEL_PATH)
pipeline = artifact["pipeline"]
model_name = artifact.get("model_name", "Ensemble Classifier")
final_metrics = artifact.get("final_test_metrics", {})
base_metrics = artifact.get("baseline_test_metrics", {})
app_sector_map = {**DEFAULT_APP_SECTORS, **artifact.get("app_sector_map", {})}

# Sidebar: Model Performance & Project Metadata
with st.sidebar:
    st.header("Model Overview")
    st.markdown(f"**Selected Complex Model:** {model_name}")
    if artifact.get("dataset_rows_clean"):
        st.markdown(f"**Training Corpus Size:** {artifact['dataset_rows_clean']:,} clean Sri Lankan reviews")

    if final_metrics:
        st.divider()
        st.subheader("Held-Out Test Metrics")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{final_metrics.get('Accuracy', 0)*100:.1f}%")
        c2.metric("Weighted F1", f"{final_metrics.get('Weighted F1', 0)*100:.1f}%")
        st.metric("ROC-AUC", f"{final_metrics.get('ROC-AUC', 0):.4f}")

        if base_metrics:
            gain = (final_metrics.get("Weighted F1", 0) - base_metrics.get("Weighted F1", 0)) * 100
            st.caption(f"Gain over Decision Tree Baseline: **+{gain:.1f}% Weighted F1**")

    st.divider()
    st.caption("Supports **English**, **Singlish**, and **Sinhala Unicode** customer feedback.")

# Tabs: Single Message Triage vs. Bulk CSV Analyzer
tab_single, tab_batch = st.tabs(["Single Feedback Triage", "Batch CSV Analyzer"])

with tab_single:
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""
    if "app_choice" not in st.session_state:
        st.session_state["app_choice"] = "MyDialog"

    st.subheader("Quick Sri Lankan Examples")
    btn_cols = st.columns(3)
    for idx, (label, sample_app, sample_txt) in enumerate(SAMPLE_REVIEWS):
        if btn_cols[idx % 3].button(label, use_container_width=True):
            st.session_state["app_choice"] = sample_app
            st.session_state["review_input"] = sample_txt

    st.divider()
    col_in, col_out = st.columns([1.15, 1.0], gap="large")

    with col_in:
        app_options = list(app_sector_map.keys())
        default_idx = app_options.index(st.session_state["app_choice"]) if st.session_state["app_choice"] in app_options else 0
        selected_app = st.selectbox("Sri Lankan App / Service", options=app_options, index=default_idx)
        selected_sector = app_sector_map.get(selected_app, "Unknown")
        st.caption(f"Detected Service Sector: **{selected_sector}**")

        review_text = st.text_area(
            "Customer Review / Complaint Message (English, Singlish, or Sinhala)",
            value=st.session_state["review_input"],
            height=160,
            placeholder="e.g., OTP enne na, app eka crash wenawa / මේ ඇප් එක වැඩ කරන්නේ නෑ...",
        )

        c_run, c_clr = st.columns([2, 1])
        run_clicked = c_run.button("Analyze Feedback", type="primary", use_container_width=True)
        if c_clr.button("Clear", use_container_width=True):
            st.session_state["review_input"] = ""
            st.rerun()

    with col_out:
        st.subheader("Triage Result")
        if run_clicked:
            if len(review_text.strip()) < 4:
                st.warning("Please enter a customer review or complaint (at least 4 characters).")
            else:
                X_one = build_features_df([review_text], [selected_app], [selected_sector])
                p_comp = float(pipeline.predict_proba(X_one)[0, 1])
                p_sat = 1.0 - p_comp
                tier, level, action, v_stars = classify_triage(p_comp)

                if level == "error":
                    st.error(f"**{tier}**")
                elif level == "warning":
                    st.warning(f"**{tier}**")
                else:
                    st.success(f"**{tier}**")

                m1, m2, m3 = st.columns(3)
                m1.metric("Complaint Prob.", f"{p_comp*100:.1f}%")
                m2.metric("Satisfied Prob.", f"{p_sat*100:.1f}%")
                m3.metric("Virtual Rating", f"{v_stars:.1f} / 5.0 ★")

                st.markdown(f"**Recommended Action:** {action}")

                prob_df = pd.DataFrame({
                    "Class": ["Complaint (Negative)", "Satisfied (Positive)"],
                    "Probability": [p_comp, p_sat],
                }).set_index("Class")
                st.bar_chart(prob_df, horizontal=True)

                script_label = "Sinhala Unicode" if X_one.loc[0, "contains_sinhala"] == 1 else "English / Singlish"
                st.caption(
                    f"Detected Script: **{script_label}** | Cleaned Words: **{int(X_one.loc[0, 'word_count'])}** | "
                    f"Model: **{model_name}**"
                )
        else:
            st.info("Enter a customer message or click one of the Sri Lankan examples above, then press **Analyze Feedback**.")

with tab_batch:
    st.subheader("Bulk Customer Feedback Triage Dashboard")
    st.markdown(
        "Upload a CSV containing customer feedback (for example, exported Facebook comments, chat logs, or Play Store reviews) "
        "to automatically score complaint risk and download a triaged report."
    )
    uploaded_csv = st.file_uploader("Upload Feedback CSV", type=["csv"])

    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        st.write(f"Loaded **{len(batch_df):,}** rows with columns: `{list(batch_df.columns)}`")

        text_col = st.selectbox("Select Text Column", options=list(batch_df.columns))
        batch_app = st.selectbox("Default App / Service (if not in CSV)", options=list(app_sector_map.keys()))

        if st.button("Run Batch Triage", type="primary"):
            texts = batch_df[text_col].fillna("").astype(str).tolist()
            apps = batch_df["app_name"].fillna(batch_app).tolist() if "app_name" in batch_df.columns else [batch_app] * len(texts)
            sectors = [app_sector_map.get(a, "Unknown") for a in apps]

            X_batch = build_features_df(texts, apps, sectors)
            probs = pipeline.predict_proba(X_batch)[:, 1]

            tiers, stars = [], []
            for p in probs:
                t, _, _, vs = classify_triage(float(p))
                tiers.append(t)
                stars.append(vs)

            out_df = batch_df.copy()
            out_df["complaint_probability"] = np.round(probs, 4)
            out_df["triage_category"] = tiers
            out_df["virtual_star_rating"] = stars

            k1, k2, k3 = st.columns(3)
            high_pct = (out_df["triage_category"] == "High-Priority Complaint").mean() * 100
            k1.metric("Total Analyzed", f"{len(out_df):,}")
            k2.metric("High-Priority Complaints", f"{high_pct:.1f}%")
            k3.metric("Avg. Virtual Rating", f"{out_df['virtual_star_rating'].mean():.2f} ★")

            st.bar_chart(out_df["triage_category"].value_counts())
            st.dataframe(out_df.head(50), use_container_width=True)

            csv_bytes = out_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="Download Triaged Results CSV",
                data=csv_bytes,
                file_name="triaged_sri_lanka_feedback.csv",
                mime="text/csv",
            )
