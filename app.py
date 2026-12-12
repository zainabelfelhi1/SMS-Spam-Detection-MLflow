
import mlflow
import streamlit as st
import pandas as pd
import plotly.express as px
import re
import nltk

from datetime import datetime
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from streamlit_option_menu import option_menu


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SMS Guard",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CSS
# ==========================================

with open("assets/style.css", "r", encoding="utf-8") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )


# ==========================================
# 3. CHARGEMENT DES DONNEES ET DU MODELE
# ==========================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")


@st.cache_resource
def load_model():
    return mlflow.sklearn.load_model(
        "models:/SMS_Spam_Classifier@champion"
    )


@st.cache_data
def load_data():
    return pd.read_csv("data/spam_clean.csv")


model = load_model()
df = load_data()


# ==========================================
# 4. PRETRAITEMENT
# ==========================================

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_sms(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


# ==========================================
# 5. HISTORIQUE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# 6. SIDEBAR MODERNE
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 15px 5px 25px 5px;">
            <h1 style="color:white; font-size:27px;">
                📩 SMS Guard
            </h1>
            <p style="color:#aab1c5; font-size:13px;">
                Intelligent Spam Detection
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    page = option_menu(
        menu_title="MAIN MENU",
        options=[
            "Dashboard",
            "SMS Detection",
            "Prediction History",
            "Model Performance"
        ],
        icons=[
            "speedometer2",
            "shield-check",
            "clock-history",
            "graph-up"
        ],
        menu_icon="grid",
        default_index=0,
        styles={
            "container": {
                "padding": "5px",
                "background-color": "#151a2d"
            },
            "icon": {
                "color": "#aab1c5",
                "font-size": "18px"
            },
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "7px 0",
                "padding": "12px",
                "color": "#d5d9e5",
                "border-radius": "10px"
            },
            "nav-link-selected": {
                "background-color": "#6254e8",
                "color": "white",
                "font-weight": "600"
            }
        }
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="color:#aab1c5; font-size:12px;">
            <p>Machine Learning Project</p>
            <p>Linear SVC + MLflow</p>
            <p>Version 1.0</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    total = len(df)
    ham = int((df["label"] == "ham").sum())
    spam = int((df["label"] == "spam").sum())
    spam_rate = spam / total * 100

    st.markdown(
        """
        <div class="hero">
            <h1>Dashboard Overview</h1>
            <p>Welcome to SMS Guard. Monitor your SMS classification system.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, "📨", "Total SMS", f"{total:,}"),
        (col2, "✅", "Normal Messages", f"{ham:,}"),
        (col3, "🚨", "Spam Messages", f"{spam:,}"),
        (col4, "📊", "Spam Rate", f"{spam_rate:.2f}%")
    ]

    for col, icon, label, value in cards:

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon">{icon}</div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    # CHARTS

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-heading">SMS Distribution</div>',
            unsafe_allow_html=True
        )

        fig = px.pie(
            names=["HAM", "SPAM"],
            values=[ham, spam],
            hole=0.68,
            color_discrete_sequence=[
                "#6254e8",
                "#ff6b81"
            ]
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=14
        )

        fig.update_layout(
            height=360,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(t=20, b=20, l=20, r=20),
            legend_title=""
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown(
            '<div class="section-heading">Messages by Category</div>',
            unsafe_allow_html=True
        )

        chart_df = pd.DataFrame({
            "Category": ["HAM", "SPAM"],
            "Count": [ham, spam]
        })

        fig = px.bar(
            chart_df,
            x="Category",
            y="Count",
            color="Category",
            text="Count",
            color_discrete_map={
                "HAM": "#6254e8",
                "SPAM": "#ff6b81"
            }
        )

        fig.update_layout(
            height=360,
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(t=20, b=20, l=20, r=20)
        )

        fig.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # MODEL PERFORMANCE

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    p1, p2, p3, p4 = st.columns(4)

    p1.metric("Accuracy", "98.74%")
    p2.metric("Precision", "96.83%")
    p3.metric("Recall", "93.13%")
    p4.metric("F1-Score", "94.94%")

    st.caption(
        "Optimized Linear SVC | GridSearchCV | MLflow"
    )


# ==========================================
# 8. SMS DETECTION
# ==========================================

elif page == "SMS Detection":

    st.markdown(
        """
        <div class="hero">
            <h1>SMS Detection</h1>
            <p>Analyze a message and identify unwanted SMS using Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        st.markdown(
            '<div class="section-heading">Enter your SMS message</div>',
            unsafe_allow_html=True
        )

        with st.form("sms_form"):

            sms = st.text_area(
                "Message",
                height=190,
                placeholder="Write or paste your SMS message here..."
            )

            submitted = st.form_submit_button(
                "🔍 Analyze Message",
                use_container_width=True
            )

        if submitted:

            if not sms.strip():

                st.warning("Please enter an SMS message.")

            else:

                # Prétraitement du SMS
                processed = preprocess_sms(sms)

                # Prédiction avec le modèle MLflow
                prediction = model.predict([processed])[0]

                # Score de décision
                score = float(
                    model.decision_function([processed])[0]
                )

                st.markdown(
                    '<div class="section-heading">Analysis Result</div>',
                    unsafe_allow_html=True
                )

                if prediction == "spam":

                    st.error("🚨 SPAM DETECTED")

                else:

                    st.success("✅ NORMAL MESSAGE (HAM)")

                r1, r2 = st.columns(2)

                r1.metric(
                    "Prediction",
                    prediction.upper()
                )

                r2.metric(
                    "Decision Score",
                    f"{score:.4f}"
                )

                with st.expander("View text preprocessing"):
                    st.write(processed)

                # SAVE HISTORY

                st.session_state.history.insert(
                    0,
                    {
                        "Message": sms,
                        "Prediction": prediction.upper(),
                        "Score": round(score, 4),
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    }
                )

    with col2:

        st.markdown(
            '<div class="section-heading">How it works</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="panel">
                <p>① Enter an SMS message</p>
                <p>② Text preprocessing</p>
                <p>③ Machine Learning analysis</p>
                <p>④ View the prediction</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-heading">Model Information</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="panel">
                <p><b>Algorithm:</b> Linear SVC</p>
                <p><b>Accuracy:</b> 98.74%</p>
                <p><b>Precision:</b> 96.83%</p>
                <p><b>Recall:</b> 93.13%</p>
                <p><b>F1-score:</b> 94.94%</p>
                <p><b>MLflow Version:</b> 2</p>
                <p><b>Alias:</b> champion</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 9. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.markdown(
        """
        <div class="hero">
            <h1>Prediction History</h1>
            <p>Review the SMS messages analyzed during this session.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        total_predictions = len(history_df)

        spam_predictions = (
            history_df["Prediction"] == "SPAM"
        ).sum()

        c1, c2 = st.columns(2)

        c1.metric("Total Predictions", total_predictions)
        c2.metric("Spam Detected", int(spam_predictions))

        st.markdown("### Recent Predictions")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.rerun()

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv,
            file_name="sms_prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No predictions yet. Go to SMS Detection to analyze a message."
        )


# ==========================================
# 10. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.markdown(
        """
        <div class="hero">
            <h1>Model Performance</h1>
            <p>Evaluation results of the optimized Linear SVC model.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Score": [
            98.74,
            96.83,
            93.13,
            94.94
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Evaluation Metrics")

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.markdown("### Metrics Comparison")

        fig = px.bar(
            metrics,
            x="Metric",
            y="Score",
            text="Score",
            color="Metric",
            color_discrete_sequence=[
                "#6254e8",
                "#8174ff",
                "#ff6b81",
                "#35b99a"
            ]
        )

        fig.update_layout(
            yaxis_range=[0, 100],
            showlegend=False,
            height=350,
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### Best Model Parameters")

    st.code(
        """
C = 2
max_features = 5000
min_df = 1
ngram_range = (1, 1)
Algorithm = LinearSVC
        """
    )

    st.success(
        "The optimized model achieved an F1-score of 94.94% on the test set."
    )
