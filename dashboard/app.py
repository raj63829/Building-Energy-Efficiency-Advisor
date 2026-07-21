"""
app.py
------
Streamlit dashboard for the AI-Powered Building Energy Efficiency Advisor.

Pages: Home, Energy Consumption, Predictions, Anomaly Detection,
       Ask AI, Reports, Settings

Run with:
    streamlit run dashboard/app.py
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from rag.chatbot import EnergyAdvisorChatbot
from rag.recommendation_engine import evaluate_rules
from utils.report_generator import generate_report_pdf

DATA_PATH = os.path.join(BASE_DIR, "data", "energy.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(
    page_title="Building Energy Efficiency Advisor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# THEME — dark "cloud console" styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    section[data-testid="stSidebar"] {
        background-color: #10151c; border-right: 1px solid #1f2733;
    }
    h1, h2, h3, h4 { color: #e6edf3 !important; }
    .metric-card {
        background: linear-gradient(145deg, #131a24, #0d1117);
        border: 1px solid #1f2733; border-radius: 10px;
        padding: 18px 20px; margin-bottom: 10px;
    }
    .metric-label { color: #8b949e; font-size: 0.8rem; text-transform: uppercase; letter-spacing: .05em; }
    .metric-value { color: #58a6ff; font-size: 1.8rem; font-weight: 700; }
    .accent-green { color: #3fb950 !important; }
    .accent-red { color: #f85149 !important; }
    .accent-amber { color: #d29922 !important; }
    .chat-bubble-user {
        background: #1f6feb22; border: 1px solid #1f6feb55; border-radius: 10px;
        padding: 10px 14px; margin: 6px 0;
    }
    .chat-bubble-ai {
        background: #131a24; border: 1px solid #1f2733; border-radius: 10px;
        padding: 10px 14px; margin: 6px 0;
    }
    div[data-testid="stMetric"] {
        background-color: #131a24; border: 1px solid #1f2733;
        border-radius: 10px; padding: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------------------------
@st.cache_data
def load_energy_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return df


@st.cache_resource
def load_prediction_model():
    model = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    with open(os.path.join(MODEL_DIR, "prediction_metrics.json")) as f:
        metrics = json.load(f)
    return model, features, metrics


@st.cache_resource
def load_anomaly_model():
    model = joblib.load(os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "anomaly_features.pkl"))
    with open(os.path.join(MODEL_DIR, "anomaly_metrics.json")) as f:
        metrics = json.load(f)
    return model, features, metrics


@st.cache_resource
def load_chatbot():
    return EnergyAdvisorChatbot()


df = load_energy_data()
rf_model, rf_features, rf_metrics = load_prediction_model()
if_model, if_features, if_metrics = load_anomaly_model()

df["if_pred_raw"] = if_model.predict(df[if_features])
df["is_anomaly_predicted"] = (df["if_pred_raw"] == -1).astype(int)
df["predicted_kwh"] = rf_model.predict(df[rf_features])

CARBON_FACTOR_KG_PER_KWH = 0.71  # representative grid-average emission factor


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
st.sidebar.markdown("## ⚡ Energy Advisor")
st.sidebar.caption("AI-Powered Building Energy Efficiency Advisor")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Energy Consumption", "🔮 Predictions", "🚨 Anomaly Detection",
     "💬 Ask AI", "📄 Reports", "⚙️ Settings"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("GNITS · College Capstone Submission")
st.sidebar.caption(f"Backend LLM mode: **{load_chatbot().backend}**")


# ===========================================================================
# HOME
# ===========================================================================
if page == "🏠 Home":
    st.title("⚡ AI-Powered Building Energy Efficiency Advisor")
    st.caption("Predict • Detect anomalies • Recommend • Ask questions in natural language (RAG)")

    latest = df.iloc[-1]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest Reading (kWh)", f"{latest['energy_kwh']:.1f}")
    col2.metric("Total (last 7 days, kWh)", f"{df.tail(24*7)['energy_kwh'].sum():,.0f}")
    col3.metric("Avg Occupancy", f"{df.tail(24*7)['occupancy_count'].mean():.0f}")
    col4.metric("Anomalies (last 7 days)", int(df.tail(24*7)['is_anomaly_predicted'].sum()))

    st.markdown("### 📈 Recent Consumption Trend (last 14 days)")
    recent = df.tail(24 * 14)
    fig = px.line(recent, x="timestamp", y="energy_kwh", template="plotly_dark",
                   labels={"energy_kwh": "Energy (kWh)", "timestamp": "Time"})
    fig.update_traces(line_color="#58a6ff")
    fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🧭 System Architecture")
    st.markdown("""
    ```
    Sensors/CSV → Preprocessing → ┬→ ML Prediction (Random Forest)
                                   └→ Anomaly Detection (Isolation Forest)
                                              │
    Knowledge Base (PDFs) → Chunking → TF-IDF Embeddings → FAISS Vector DB
                                              │
                          User Question → Retrieval → Prompt Construction
                                              │
                                   Simulated/Claude LLM → Answer
                                              │
                                    Streamlit Dashboard
    ```
    """)

    st.info("Use the sidebar to explore live consumption data, ML predictions, "
            "anomaly alerts, and the RAG-powered 'Ask AI' assistant.")


# ===========================================================================
# ENERGY CONSUMPTION
# ===========================================================================
elif page == "📊 Energy Consumption":
    st.title("📊 Energy Consumption")

    date_range = st.slider("Days to display", 1, 90, 30)
    view = df.tail(24 * date_range)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Consumption (kWh)", f"{view['energy_kwh'].sum():,.1f}")
    col2.metric("Average per Hour (kWh)", f"{view['energy_kwh'].mean():.2f}")
    carbon = view["energy_kwh"].sum() * CARBON_FACTOR_KG_PER_KWH / 1000
    col3.metric("Estimated CO₂e (tons)", f"{carbon:.2f}")

    fig1 = px.line(view, x="timestamp", y="energy_kwh", template="plotly_dark",
                    title="Hourly Energy Consumption")
    fig1.update_traces(line_color="#58a6ff")
    fig1.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
    st.plotly_chart(fig1, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        daily = view.copy()
        daily["date"] = daily["timestamp"].dt.date
        daily_sum = daily.groupby("date")["energy_kwh"].sum().reset_index()
        fig2 = px.bar(daily_sum, x="date", y="energy_kwh", template="plotly_dark",
                       title="Daily Total Consumption")
        fig2.update_traces(marker_color="#3fb950")
        fig2.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        hourly_avg = view.groupby("hour")["energy_kwh"].mean().reset_index()
        fig3 = px.bar(hourly_avg, x="hour", y="energy_kwh", template="plotly_dark",
                       title="Average Consumption by Hour of Day")
        fig3.update_traces(marker_color="#d29922")
        fig3.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("### Raw Data")
    st.dataframe(view.tail(200), use_container_width=True, height=300)


# ===========================================================================
# PREDICTIONS
# ===========================================================================
elif page == "🔮 Predictions":
    st.title("🔮 Energy Consumption Prediction")
    st.caption("Random Forest Regression — predicts hourly energy consumption (kWh)")

    m = rf_metrics["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE (kWh)", m["rmse_kwh"])
    c2.metric("MAE (kWh)", m["mae_kwh"])
    c3.metric("R² Score", m["r2_score"])

    st.markdown("### Predicted vs Actual (last 200 hours)")
    view = df.tail(200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["timestamp"], y=view["energy_kwh"], name="Actual",
                              line=dict(color="#58a6ff")))
    fig.add_trace(go.Scatter(x=view["timestamp"], y=view["predicted_kwh"], name="Predicted",
                              line=dict(color="#d29922", dash="dot")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Feature Importance")
    fi = pd.DataFrame(list(rf_metrics["feature_importance"].items()), columns=["feature", "importance"])
    fi = fi.sort_values("importance", ascending=True)
    fig_fi = px.bar(fi, x="importance", y="feature", orientation="h", template="plotly_dark")
    fig_fi.update_traces(marker_color="#58a6ff")
    fig_fi.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("### 🔧 Try a Custom Prediction")
    with st.form("predict_form"):
        cols = st.columns(4)
        temp = cols[0].slider("Temperature (°C)", 15, 42, 30)
        humidity = cols[1].slider("Humidity (%)", 20, 95, 55)
        occupancy = cols[2].slider("Occupancy count", 0, 80, 30)
        hvac = cols[3].slider("HVAC runtime (%)", 0, 100, 40)
        cols2 = st.columns(3)
        hour = cols2[0].slider("Hour of day", 0, 23, 14)
        dow = cols2[1].selectbox("Day of week", options=list(range(7)),
                                  format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
        is_weekend = 1 if dow >= 5 else 0
        submitted = st.form_submit_button("Predict Energy Consumption")

    if submitted:
        X_input = pd.DataFrame([{
            "temperature_c": temp, "humidity_pct": humidity, "occupancy_count": occupancy,
            "hour": hour, "day_of_week": dow, "is_weekend": is_weekend, "hvac_runtime_pct": hvac,
        }])[rf_features]
        pred = rf_model.predict(X_input)[0]
        st.success(f"Predicted energy consumption: **{pred:.2f} kWh**")


# ===========================================================================
# ANOMALY DETECTION
# ===========================================================================
elif page == "🚨 Anomaly Detection":
    st.title("🚨 Anomaly Detection")
    st.caption("Isolation Forest — flags abnormal hourly energy readings")

    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", if_metrics["precision"])
    c2.metric("Recall", if_metrics["recall"])
    c3.metric("F1 Score", if_metrics["f1_score"])

    view = df.tail(24 * 30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["timestamp"], y=view["energy_kwh"], mode="lines",
                              name="Energy (kWh)", line=dict(color="#58a6ff")))
    anomalies = view[view["is_anomaly_predicted"] == 1]
    fig.add_trace(go.Scatter(x=anomalies["timestamp"], y=anomalies["energy_kwh"], mode="markers",
                              name="Flagged Anomaly", marker=dict(color="#f85149", size=10, symbol="x")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                       title="Consumption with Flagged Anomalies (last 30 days)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Flagged Anomaly Records")
    anomaly_table = df[df["is_anomaly_predicted"] == 1][
        ["timestamp", "energy_kwh", "predicted_kwh", "temperature_c", "occupancy_count", "hvac_runtime_pct"]
    ].tail(30)
    st.dataframe(anomaly_table, use_container_width=True, height=300)

    st.markdown("### 🔍 Explain a Reading")
    if len(anomaly_table) > 0:
        idx = st.selectbox("Select a flagged timestamp", anomaly_table["timestamp"].astype(str).tolist())
        row = df[df["timestamp"].astype(str) == idx].iloc[0]
        rules = evaluate_rules(
            temperature_c=row["temperature_c"], occupancy_count=row["occupancy_count"],
            hvac_runtime_pct=row["hvac_runtime_pct"], hour=row["hour"], is_weekend=bool(row["is_weekend"]),
        )
        st.warning(f"Recorded {row['energy_kwh']:.1f} kWh vs predicted {row['predicted_kwh']:.1f} kWh.")
        for r in rules:
            st.write(f"- {r}")
    else:
        st.write("No anomalies flagged in the current dataset window.")


# ===========================================================================
# ASK AI (RAG)
# ===========================================================================
elif page == "💬 Ask AI":
    st.title("💬 Ask the Energy Efficiency Advisor")
    st.caption("Retrieval-Augmented Generation over the building's knowledge base "
               "(HVAC manual, energy tips, policies, standards, past reports, equipment specs)")

    bot = load_chatbot()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    latest = df.iloc[-1]
    context_data = {
        "temperature_c": float(latest["temperature_c"]),
        "occupancy_count": int(latest["occupancy_count"]),
        "hvac_runtime_pct": float(latest["hvac_runtime_pct"]),
        "energy_kwh": float(latest["energy_kwh"]),
        "predicted_kwh": float(latest["predicted_kwh"]),
        "avg_kwh": float(df["energy_kwh"].mean()),
        "hour": int(latest["hour"]),
        "is_weekend": bool(latest["is_weekend"]),
        "is_anomaly": bool(latest["is_anomaly_predicted"]),
    }

    with st.expander("ℹ️ Live context passed to the assistant (most recent reading)"):
        st.json(context_data)

    example_qs = [
        "Why was electricity consumption high yesterday?",
        "How can I reduce electricity cost?",
        "What is the recommended AC temperature setpoint?",
        "Is there any anomaly right now?",
        "What is the HVAC maintenance schedule?",
    ]
    st.write("Try:", " · ".join(f"`{q}`" for q in example_qs))

    question = st.chat_input("Ask a question about building energy usage...")
    if question:
        with st.spinner("Retrieving context and generating answer..."):
            answer, retrieved = bot.answer(question, context_data=context_data)
        st.session_state.chat_history.append((question, answer, retrieved))

    for q, a, retrieved in reversed(st.session_state.chat_history):
        st.markdown(f'<div class="chat-bubble-user">🧑 <b>You:</b> {q}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chat-bubble-ai">🤖 <b>Advisor:</b> {a}</div>', unsafe_allow_html=True)
        with st.expander("Retrieved context (RAG)"):
            for r in retrieved:
                st.write(f"**{r['source']}** (relevance score: {r['score']:.3f})")
                st.caption(r["text"][:300] + "...")


# ===========================================================================
# REPORTS
# ===========================================================================
elif page == "📄 Reports":
    st.title("📄 Reports")
    st.caption("Generate a downloadable PDF summary of consumption, model performance, and recommendations")

    last_30 = df.tail(24 * 30)
    summary_stats = {
        "Period": "Last 30 days",
        "Total Consumption (kWh)": f"{last_30['energy_kwh'].sum():,.1f}",
        "Average Hourly Consumption (kWh)": f"{last_30['energy_kwh'].mean():.2f}",
        "Peak Consumption (kWh)": f"{last_30['energy_kwh'].max():.2f}",
        "Estimated CO2e (tons)": f"{last_30['energy_kwh'].sum() * CARBON_FACTOR_KG_PER_KWH / 1000:.2f}",
        "Anomalies Flagged": int(last_30["is_anomaly_predicted"].sum()),
    }

    st.markdown("### Preview")
    st.json(summary_stats)

    latest = df.iloc[-1]
    rules = evaluate_rules(
        temperature_c=latest["temperature_c"], occupancy_count=latest["occupancy_count"],
        hvac_runtime_pct=latest["hvac_runtime_pct"], hour=latest["hour"],
        is_weekend=bool(latest["is_weekend"]),
    )

    if st.button("Generate PDF Report"):
        pdf_buffer = generate_report_pdf(
            summary_stats, rf_metrics["metrics"], if_metrics, rules
        )
        st.download_button(
            "⬇️ Download Report PDF",
            data=pdf_buffer,
            file_name="energy_efficiency_report.pdf",
            mime="application/pdf",
        )
        st.success("Report generated.")


# ===========================================================================
# SETTINGS
# ===========================================================================
elif page == "⚙️ Settings":
    st.title("⚙️ Settings")

    st.markdown("### LLM Backend")
    bot = load_chatbot()
    st.write(f"Current backend: **{bot.backend}**")
    st.markdown("""
    - **template** (default): deterministic, rule-driven natural-language generator.
      No API key or internet access required — used for offline demo/viva.
    - **claude**: if the `ANTHROPIC_API_KEY` environment variable is set before
      launching Streamlit, the assistant calls the real Claude API with the
      RAG-retrieved context injected into the prompt.
    """)

    st.markdown("### Knowledge Base Documents")
    doc_dir = os.path.join(BASE_DIR, "documents")
    for f in sorted(os.listdir(doc_dir)):
        st.write(f"- {f}")

    st.markdown("### Regenerate Data / Retrain Models")
    st.code(
        "python ml/generate_data.py\n"
        "python ml/train_prediction.py\n"
        "python ml/train_anomaly.py\n"
        "python rag/build_documents.py\n"
        "python rag/vectordb.py",
        language="bash",
    )

    st.markdown("### About")
    st.write("AI-Powered Building Energy Efficiency Advisor — GNITS academic capstone submission.")
