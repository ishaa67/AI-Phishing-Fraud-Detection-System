

import streamlit as st
import json
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Shield | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
METRICS_FILE = REPORTS_DIR / "model_metrics.json"


# ==========================================
# TRAINED MODEL LOADING
# ==========================================

import joblib

MODELS_DIR = BASE_DIR / "models"

@st.cache_resource
def load_trained_model(filename):
    """Load a trained model once and reuse it across Streamlit reruns."""
    model_path = MODELS_DIR / filename
    if not model_path.exists():
        return None
    return joblib.load(model_path)

url_model = load_trained_model("url_model.joblib")
sms_model = load_trained_model("sms_model.joblib")
transaction_model = load_trained_model("transaction_model.joblib")


# ==========================================
# CUSTOM CSS - BLACK & PURPLE THEME
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #090611, #130B24, #090611);
    color: #F8FAFC;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #100A1C;
    border-right: 1px solid #35204F;
}

[data-testid="stSidebar"] * {
    color: #E9D5FF;
}

/* Main headings */
.main-heading {
    font-size: 36px;
    font-weight: 800;
    color: #D8B4FE;
    margin-bottom: 5px;
}

.sub-heading {
    font-size: 15px;
    color: #A78BFA;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    font-size: 23px;
    font-weight: 700;
    color: #E9D5FF;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* Dashboard cards */
.dashboard-card {
    background: linear-gradient(145deg, #211333, #171022);
    border: 1px solid #633A91;
    border-radius: 16px;
    padding: 22px;
    min-height: 145px;
    margin-bottom: 15px;
    box-shadow: 0 5px 18px rgba(124, 58, 237, 0.10);
}

.dashboard-card:hover {
    border-color: #C084FC;
}

.card-icon {
    font-size: 30px;
    margin-bottom: 10px;
}

.card-title {
    color: #E9D5FF;
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 8px;
}

.card-description {
    color: #B9A6CE;
    font-size: 13px;
}

/* Status card */
.status-card {
    background: #1A1028;
    border: 1px solid #553477;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #A855F7);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
    min-height: 42px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #9333EA, #C084FC);
    color: white;
    border: none;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #1A1028;
    color: white;
    border: 1px solid #633A91;
    border-radius: 8px;
}

/* Select box */
.stSelectbox div[data-baseweb="select"] {
    background-color: #1A1028;
}

/* Dividers */
hr {
    border-color: #39234F;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #1A1028;
    border: 1px solid #553477;
    padding: 15px;
    border-radius: 12px;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def show_heading(title, subtitle):
    st.markdown(
        f'<div class="main-heading">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="sub-heading">{subtitle}</div>',
        unsafe_allow_html=True
    )


def show_card(icon, title, description):
    st.markdown(f"""
    <div class="dashboard-card">
        <div class="card-icon">{icon}</div>
        <div class="card-title">{title}</div>
        <div class="card-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# MODEL PERFORMANCE DATA
# ==========================================

def load_model_metrics():
    """
    Reads evaluation metrics from reports/model_metrics.json.
    The file can be created after ML models are evaluated.
    """

    if not METRICS_FILE.exists():
        return None

    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("## 🛡️ AI SHIELD")
st.sidebar.caption("PHISHING & FRAUD DETECTION")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "URL Scanner",
        "SMS / Email Checker",
        "Transaction Checker",
        "Fake Job Checker",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("Website Running")
st.sidebar.caption(
    "Models loaded: "
    + f"URL {'✓' if url_model is not None else '✗'} | "
    + f"SMS {'✓' if sms_model is not None else '✗'} | "
    + f"Transaction {'✓' if transaction_model is not None else '✗'}"
)

st.sidebar.caption("Academic Project | Diploma IT")


# ==========================================
# 1. DASHBOARD
# ==========================================

if page == "Dashboard":

    show_heading(
        "AI SHIELD",
        "Artificial Intelligence Based Phishing & Fraud Detection System"
    )

    st.markdown(
        "### Welcome to your Cyber Security Dashboard"
    )

    st.write(
        "Detect potentially suspicious URLs, messages, transactions "
        "and job offers using Machine Learning."
    )

    st.divider()

    st.markdown(
        '<div class="section-heading">Detection Modules</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        show_card(
            "🔗",
            "URL Phishing Detection",
            "Analyze website URLs and identify suspicious patterns."
        )

        show_card(
            "📩",
            "SMS / Email Spam Detection",
            "Check messages for spam and potentially fraudulent content."
        )

    with col2:
        show_card(
            "💳",
            "Transaction Fraud Detection",
            "Analyze transaction details for suspicious patterns."
        )

        show_card(
            "💼",
            "Fake Job / Offer Detection",
            "Check job and offer messages for suspicious content."
        )

    st.divider()

    st.markdown("### Project Technology")

    col1, col2, col3, col4 = st.columns(4)

    col1.info("Python")
    col2.info("Machine Learning")
    col3.info("Scikit-learn")
    col4.info("Streamlit")

    st.caption(
        "Note: Predictions will be available after connecting and testing "
        "the trained Machine Learning models."
    )


# ==========================================
# 2. URL SCANNER
# ==========================================

elif page == "URL Scanner":

    show_heading(
        "🔗 URL PHISHING SCANNER",
        "Analyze a website URL for potentially suspicious patterns."
    )

    url = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("SCAN URL", use_container_width=True):

        if not url.strip():
            st.warning("Please enter a website URL.")

        else:
            if url_model is None:
                st.error("URL model file not found. Check models/url_model.joblib.")
            else:
                try:
                    prediction = int(url_model.predict([url.strip()])[0])
                    st.subheader("URL Scan Result")
                    st.write(f"Model output label: **{prediction}**")
                    if prediction == 1:
                        st.warning("The model classified this URL as class 1 (potentially suspicious, if class 1 means phishing in your dataset).")
                    else:
                        st.success("The model classified this URL as class 0 (check your dataset label meaning before interpreting it as safe).")
                    if hasattr(url_model, "predict_proba"):
                        probabilities = url_model.predict_proba([url.strip()])[0]
                        st.caption("Model class probabilities:")
                        st.json({
                            str(label): round(float(prob), 4)
                            for label, prob in zip(url_model.classes_, probabilities)
                        })
                    st.caption("Academic prototype only. This prediction is not a guarantee that a URL is safe or malicious.")
                except Exception as error:
                    st.error(f"Could not analyze this URL: {error}")


# ==========================================
# 3. SMS / EMAIL CHECKER
# ==========================================

elif page == "SMS / Email Checker":

    show_heading(
        "📩 SMS / EMAIL CHECKER",
        "Analyze a message for spam or suspicious content."
    )

    message = st.text_area(
        "Enter SMS or Email Message",
        placeholder="Paste your message here...",
        height=180
    )

    if st.button("CHECK MESSAGE", use_container_width=True):

        if not message.strip():
            st.warning("Please enter a message.")

        else:
            if sms_model is None:
                st.error("SMS model file not found. Check models/sms_model.joblib.")
            else:
                try:
                    prediction = int(sms_model.predict([message.strip()])[0])
                    st.subheader("Message Scan Result")
                    st.write(f"Model output label: **{prediction}**")
                    if prediction == 1:
                        st.warning("The model classified this message as class 1 (check whether class 1 means spam/fraud in your dataset).")
                    else:
                        st.success("The model classified this message as class 0 (check your dataset label meaning before interpreting it as safe).")
                    if hasattr(sms_model, "predict_proba"):
                        probabilities = sms_model.predict_proba([message.strip()])[0]
                        st.caption("Model class probabilities:")
                        st.json({
                            str(label): round(float(prob), 4)
                            for label, prob in zip(sms_model.classes_, probabilities)
                        })
                    st.caption("Academic prototype only. This prediction is not a guarantee that a message is safe or fraudulent.")
                except Exception as error:
                    st.error(f"Could not analyze this message: {error}")


# ==========================================
# 4. TRANSACTION CHECKER
# ==========================================

elif page == "Transaction Checker":

    show_heading(
        "💳 TRANSACTION FRAUD CHECKER",
        "Check transaction details using the trained fraud detection model."
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0
    )

    hour = st.number_input(
        "Transaction Hour (0-23)",
        min_value=0,
        max_value=23,
        value=12
    )

    distance_km = st.number_input(
        "Distance from usual location (km)",
        min_value=0.0,
        value=1.0,
        step=0.5
    )

    new_device = st.selectbox(
        "Is this a new device?",
        options=[0, 1],
        format_func=lambda value: "Yes" if value == 1 else "No"
    )

    international = st.selectbox(
        "Is this an international transaction?",
        options=[0, 1],
        format_func=lambda value: "Yes" if value == 1 else "No"
    )

    failed_attempts = st.number_input(
        "Previous failed attempts",
        min_value=0,
        value=0,
        step=1
    )

    if st.button("CHECK TRANSACTION", use_container_width=True):
        if transaction_model is None:
            st.error("Transaction model file not found. Check models/transaction_model.joblib.")
        else:
            try:
                transaction_input = [[
                    amount,
                    hour,
                    distance_km,
                    new_device,
                    international,
                    failed_attempts
                ]]
                prediction = int(transaction_model.predict(transaction_input)[0])
                st.subheader("Transaction Scan Result")
                st.write(f"Model output label: **{prediction}**")
                if prediction == 1:
                    st.warning("The model classified this transaction as class 1 (check whether class 1 means fraud in your dataset).")
                else:
                    st.success("The model classified this transaction as class 0 (check your dataset label meaning before interpreting it as normal).")
                if hasattr(transaction_model, "predict_proba"):
                    probabilities = transaction_model.predict_proba(transaction_input)[0]
                    st.caption("Model class probabilities:")
                    st.json({
                        str(label): round(float(prob), 4)
                        for label, prob in zip(transaction_model.classes_, probabilities)
                    })
                st.caption("Academic prototype only. This prediction is not a guarantee that a transaction is safe or fraudulent.")
            except Exception as error:
                st.error(f"Could not analyze this transaction: {error}")


# ==========================================
# 5. FAKE JOB CHECKER
# ==========================================

elif page == "Fake Job Checker":

    show_heading(
        "💼 FAKE JOB / OFFER CHECKER",
        "Analyze job offers and identify potentially suspicious messages."
    )

    offer = st.text_area(
        "Enter Job / Offer Details",
        placeholder="Paste job offer details here...",
        height=180
    )

    if st.button("CHECK JOB OFFER", use_container_width=True):

        if not offer.strip():
            st.warning("Please enter job offer details.")

        else:
            if sms_model is None:
                st.error("Message model file not found. Check models/sms_model.joblib.")
            else:
                try:
                    prediction = int(sms_model.predict([offer.strip()])[0])
                    st.subheader("Job Offer Text Check")
                    st.write(f"Message model output label: **{prediction}**")
                    st.info("This uses the SMS/message model as a basic text check. It is not a separately trained fake-job detector.")
                    if hasattr(sms_model, "predict_proba"):
                        probabilities = sms_model.predict_proba([offer.strip()])[0]
                        st.caption("Model class probabilities:")
                        st.json({
                            str(label): round(float(prob), 4)
                            for label, prob in zip(sms_model.classes_, probabilities)
                        })
                except Exception as error:
                    st.error(f"Could not analyze this offer: {error}")


# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    show_heading(
        "📊 MODEL PERFORMANCE",
        "Evaluation results of the trained Machine Learning models."
    )

    metrics = load_model_metrics()

    if metrics is None:

        st.warning(
            "Model evaluation report is not available yet."
        )

        st.write(
            "After the ML team completes model training and evaluation, "
            "their actual results can be displayed here."
        )

        st.markdown("### Expected Evaluation Measures")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Accuracy**")
            st.caption("Overall percentage of correct predictions.")

            st.markdown("**Precision**")
            st.caption("How many predicted positive cases were correct.")

        with col2:
            st.markdown("**Recall**")
            st.caption("How many actual positive cases were detected.")

            st.markdown("**F1 Score**")
            st.caption("Combined measure of precision and recall.")

        st.info(
            "No sample or imaginary accuracy values are shown. "
            "Actual evaluation results will appear after model testing."
        )

    else:

        st.success("Model evaluation report loaded.")

        for model_name, results in metrics.items():

            st.markdown(f"### {model_name}")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{results.get('accuracy', 0):.2%}"
            )

            col2.metric(
                "Precision",
                f"{results.get('precision', 0):.2%}"
            )

            col3.metric(
                "Recall",
                f"{results.get('recall', 0):.2%}"
            )

            col4.metric(
                "F1 Score",
                f"{results.get('f1_score', 0):.2%}"
            )

            st.divider()


# ==========================================
# 7. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    show_heading(
        "ABOUT AI SHIELD",
        "AI-Based Phishing & Fraud Detection System"
    )

    st.markdown("### Project Overview")

    st.write("""
    This academic project uses Machine Learning techniques
    to identify potentially suspicious online activities.

    The system contains four main detection modules:
    """)

    st.markdown("""
    1. URL Phishing Detection
    2. SMS / Email Spam Detection
    3. Transaction Fraud Detection
    4. Fake Job / Offer Detection
    """)

    st.markdown("### Technologies Used")

    st.markdown("""
    - Python
    - Machine Learning
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.markdown("### Project Purpose")

    st.write(
        "The purpose of this project is to demonstrate how "
        "Machine Learning can help identify potentially fraudulent "
        "digital activities."
    )

    st.info(
        "This is an academic prototype, not a guarantee that a "
        "website, message or transaction is safe."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#A78BFA;'>"
    "AI SHIELD | AI-Based Phishing & Fraud Detection System"
    "</center>",
    unsafe_allow_html=True
)
