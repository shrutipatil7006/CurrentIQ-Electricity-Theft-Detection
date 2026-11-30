
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ---------------- MODEL ----------------
model_data = joblib.load("electricity_theft_model.pkl")

model = model_data["model"]
threshold = model_data["threshold"]
features = model_data["features"]

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CurrentIQ | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- DARK THEME ----------------
BG = "#080F1E"
CARD = "#13243D"
CYAN = "#22D3EE"
GREEN = "#20D6A0"
RED = "#FF647C"
TEXT = "#EAF2FF"
MUTED = "#91A8C6"

st.markdown("""
<style>
.stApp {
    background: #080F1E;
    color: #EAF2FF;
}
[data-testid="stSidebar"] {
    background: #101B30;
    border-right: 1px solid #263B59;
}
[data-testid="stSidebar"] * {
    color: #EAF2FF;
}
h1, h2, h3 {
    color: #EAF2FF !important;
}
div[data-testid="stMetric"] {
    background: #13243D;
    border: 1px solid #294568;
    border-radius: 14px;
    padding: 18px;
}
div[data-testid="stMetric"] label {
    color: #91A8C6 !important;
}
div[data-testid="stMetricValue"] {
    color: #22D3EE !important;
}
div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg,#087CF0,#08C6D9);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 45px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- PLOTLY THEME ----------------
def dark_chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Arial"),
        height=height,
        margin=dict(l=25, r=25, t=55, b=35),
        hoverlabel=dict(bgcolor="#203754"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(
        gridcolor="#263B59",
        zerolinecolor="#263B59"
    )
    fig.update_yaxes(
        gridcolor="#263B59",
        zerolinecolor="#263B59"
    )
    return fig

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("# ⚡ CurrentIQ")
    st.caption("AI ENERGY INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Theft Detection", "Analytics", "About Project"]
    )

    st.divider()
    st.markdown("### MODEL STATUS")
    st.success("Random Forest Loaded")
    st.caption("26 electricity reading features")

# ---------------- HEADER ----------------
st.markdown("# ⚡ CurrentIQ")
st.caption("AI-powered electricity consumption analytics and anomaly screening")
st.divider()

# ---------------- OVERVIEW ----------------
if page == "Overview":

    st.subheader("System Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("ML Algorithm", "Random Forest")
    c2.metric("Detection Threshold", f"{threshold * 100:.0f}%")
    c3.metric("Input Features", len(features))

    st.write("")

    left, right = st.columns([1.5, 1])

    # Feature importance graph
    with left:
        st.subheader("📊 Top 10 Feature Importance")

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=True).tail(10)

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            text=importance["Importance"].round(4),
            color="Importance",
            color_continuous_scale=["#087CF0", "#22D3EE"]
        )

        fig.update_traces(textposition="outside")
        fig.update_layout(
            coloraxis_showscale=False,
            xaxis_title="Importance Score",
            yaxis_title="Electricity Reading Date"
        )

        st.plotly_chart(
            dark_chart(fig, 440),
            use_container_width=True
        )

    # Model information
    with right:
        st.subheader("🧠 Model Information")

        st.markdown("""
        <div style="
            background:#13243D;
            padding:25px;
            border-radius:15px;
            border:1px solid #294568;
        ">
        <h2 style="color:#22D3EE;">Random Forest</h2>
        <p style="color:#EAF2FF;">
        An ensemble machine learning algorithm that
        analyzes electricity consumption patterns.
        </p>
        <hr style="border-color:#294568;">
        <p>⚡ Input variables: 26 daily readings</p>
        <p>🎯 Detection threshold: Model threshold</p>
        <p>📁 Dataset: SGCC sample</p>
        <p>📊 Output: Class 0 / Class 1</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Feature importance shows the model's relative use of each "
        "feature. It does not prove that a particular reading indicates theft."
    )

# ---------------- THEFT DETECTION ----------------
elif page == "Theft Detection":

    st.subheader("🔍 Electricity Theft Screening")
    st.write("Enter the daily electricity readings.")

    with st.form("reading_form"):

        readings = {}

        with st.expander("⚡ Enter 26 Electricity Readings", expanded=True):
            col1, col2 = st.columns(2)

            for i, feature in enumerate(features):
                minimum = float(model_data["minimum"][feature])
                maximum = float(model_data["maximum"][feature])

                with (col1 if i % 2 == 0 else col2):
                    readings[feature] = st.number_input(
                        str(feature),
                        min_value=minimum,
                        max_value=maximum,
                        value=minimum,
                        format="%.4f",
                        key=f"reading_{i}"
                    )

        detect = st.form_submit_button(
            "⚡ ANALYZE CONSUMPTION",
            use_container_width=True
        )

    if detect:
        input_data = pd.DataFrame(
            [[readings[f] for f in features]],
            columns=features
        )

        probabilities = model.predict_proba(input_data)[0]
        class_1_index = list(model.classes_).index(1)
        class_0_index = list(model.classes_).index(0)

        score = float(probabilities[class_1_index])
        prediction = int(score >= threshold)

        st.session_state["readings"] = readings
        st.session_state["score"] = score
        st.session_state["prediction"] = prediction
        st.session_state["probabilities"] = probabilities
        st.session_state["class_0_index"] = class_0_index
        st.session_state["class_1_index"] = class_1_index

    if "prediction" in st.session_state:

        prediction = st.session_state["prediction"]
        score = st.session_state["score"]
        probabilities = st.session_state["probabilities"]

        st.divider()
        st.subheader("📡 Prediction Results")

        a, b, c = st.columns(3)
        a.metric("Predicted Class", prediction)
        b.metric("Class 1 Score", f"{score * 100:.2f}%")
        c.metric("Threshold", f"{threshold * 100:.0f}%")

        if prediction == 1:
            st.error("⚠️ Class 1 predicted — further investigation recommended.")
        else:
            st.success("✅ Class 0 predicted — not flagged as Class 1.")

        # Probability donut chart
        labels = ["Class 0", "Class 1"]
        values = [
            float(probabilities[st.session_state["class_0_index"]]) * 100,
            float(probabilities[st.session_state["class_1_index"]]) * 100
        ]

        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=0.65,
            marker=dict(colors=[GREEN, CYAN]),
            textinfo="label+percent"
        )])

        fig.update_layout(
            title="Prediction Probability Distribution",
            annotations=[dict(
                text=f"{score * 100:.1f}%",
                x=0.5, y=0.5,
                font_size=24,
                showarrow=False,
                font_color=TEXT
            )]
        )

        st.plotly_chart(
            dark_chart(fig, 380),
            use_container_width=True
        )

        st.caption(
            "These are model output scores, not verified probabilities of theft. "
            "A prediction is an investigation indicator, not proof."
        )

# ---------------- ANALYTICS ----------------
elif page == "Analytics":

    st.subheader("📈 Electricity Analytics")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.markdown("### 🏆 Feature Importance Ranking")

    fig = px.bar(
        importance.head(10).sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#087CF0", "#22D3EE"]
    )

    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Importance Score",
        yaxis_title="Reading Date"
    )

    st.plotly_chart(
        dark_chart(fig, 430),
        use_container_width=True
    )

    if "readings" in st.session_state:

        readings = st.session_state["readings"]

        consumption = pd.DataFrame({
            "Date": features,
            "Consumption": [readings[f] for f in features]
        })

        consumption["Date"] = pd.to_datetime(
            consumption["Date"],
            format="%m/%d/%Y",
            errors="coerce"
        )

        consumption = consumption.dropna().sort_values("Date")

        fig = px.line(
            consumption,
            x="Date",
            y="Consumption",
            markers=True,
            title="Daily Electricity Consumption Pattern"
        )

        fig.update_traces(
            line=dict(color=GREEN, width=3),
            marker=dict(size=7)
        )

        st.plotly_chart(
            dark_chart(fig, 400),
            use_container_width=True
        )

    else:
        st.info(
            "First make a prediction in the Theft Detection page "
            "to view its consumption graph."
        )

# ---------------- ABOUT ----------------
elif page == "About Project":

    st.subheader("About CurrentIQ")

    st.markdown("""
    ### ⚡ AI-Based Electricity Theft Detection

    CurrentIQ is an academic machine learning project that uses
    historical electricity consumption readings to predict dataset labels.

    **Technology Stack**
    - Python
    - Pandas
    - Scikit-learn
    - Random Forest
    - Streamlit
    - Plotly
    - Joblib

    **Model Output**

    Class 0 and Class 1 predictions based on the trained model.
    """)

    st.warning(
        "Verify the dataset's class definitions before assigning "
        "the labels a theft or normal interpretation."
    )

# ---------------- FOOTER ----------------
st.divider()
st.caption("CurrentIQ | AI ENERGY ANALYTICS | Academic Project")
