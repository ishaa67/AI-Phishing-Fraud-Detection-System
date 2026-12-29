

import streamlit as st
import html
import json
import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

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
    padding-top: 4rem;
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

/* ---------- Cyber theme ---------- */
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Rajdhani:wght@500;700&display=swap');
.stApp, [data-testid="stHeader"] { background: #070B16; }
.stApp { font-family: 'Rajdhani', sans-serif;
    background-image: linear-gradient(#0E1626 1px, transparent 1px), linear-gradient(90deg, #0E1626 1px, transparent 1px);
    background-size: 40px 40px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
.block-container { max-width: 1100px; }
.main-heading, .sub-heading { text-align: center; }
.main-heading, .section-heading, .card-title, .verdict, h3 { font-family: 'Orbitron', sans-serif !important; color: #5EE7F5; }
.sub-heading { color: #5B9BB0; border-bottom: 1px solid #16323F; padding-bottom: 18px; }
.dashboard-card, [data-testid="stMetric"], .ring-box, .verdict-box {
    background: #0D1322; border: 1px solid #1D3A4A; border-radius: 8px; box-shadow: none; }
.dashboard-card { margin-bottom: 6px; }
.dashboard-card:hover { border-color: #5EE7F5; }
.card-description { color: #8FA3B8; font-size: 15px; }
.stButton > button, .stButton > button:hover, .stDownloadButton > button {
    background: #132634; color: #5EE7F5; border: 1px solid #5EE7F5; border-radius: 4px;
    font-family: 'Orbitron', sans-serif; letter-spacing: 1px; }
.stButton > button:hover { background: #1C3B4C; color: white; border: 1px solid #5EE7F5; }
.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: #05080F; color: #5EE7F5; border: 1px solid #2B6777; border-radius: 4px; }
.verdict-box, .ring-box { display: flex; align-items: center; gap: 28px; padding: 24px; margin: 12px 0; flex-wrap: wrap; }
.ring { width: 130px; height: 130px; border-radius: 50%; flex-shrink: 0; display: flex; align-items: center; justify-content: center; }
.ring span { width: 106px; height: 106px; border-radius: 50%; background: #0D1322; display: flex;
    align-items: center; justify-content: center; font: 800 24px 'Orbitron', sans-serif; color: white; }
.verdict { font-size: 32px; font-weight: 800; }
.target { background: #05080F; border-left: 3px solid #5EE7F5; padding: 10px 14px; margin-top: 12px;
    font-family: monospace; word-break: break-all; }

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


def show_ring(percent, label, color="#8B5CF6"):
    st.markdown(
        f'<div class="ring-box"><div class="ring" style="background:conic-gradient('
        f'{color} {percent}%, #262140 0)"><span>{percent:.0f}%</span></div>'
        f'<div class="card-title">{label}</div></div>',
        unsafe_allow_html=True
    )


def show_verdict(model, value, prediction, bad, good):
    color = "#EF4444" if prediction == 1 else "#22C55E"
    ring = ""
    classes = list(getattr(model, "classes_", []))
    if 1 in classes and hasattr(model, "predict_proba"):
        percent = float(model.predict_proba([value])[0][classes.index(1)]) * 100
        ring = (f'<div><div class="ring" style="background:conic-gradient({color} {percent}%, #1B2437 0)">'
                f'<span>{percent:.0f}%</span></div><div>Threat probability</div></div>')
    st.markdown(
        f'<div class="verdict-box">{ring}<div style="flex:1;min-width:220px">'
        f'<div class="verdict" style="color:{color}">{bad if prediction == 1 else good}</div>'
        f'<div class="target">TARGET: {html.escape(value[:200])}</div></div></div>',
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
# WARNING SIGNS (RULE-BASED, NOT THE MODEL'S REASONING)
# ==========================================

def find_words(text, words):
    return [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", text.lower())]


def url_signs(url):
    signs = []
    try:
        parsed = urlparse(url if "://" in url else "//" + url)
        host = parsed.hostname or ""
    except ValueError:
        return ["URL format looks invalid"]
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        signs.append("Uses an IP address instead of a domain name")
    elif host.count(".") >= 3:
        signs.append("Has many subdomains")
    if "@" in parsed.netloc:
        signs.append("Contains '@' before the real domain")
    if url.lower().startswith("http://"):
        signs.append("Does not use HTTPS")
    if len(url) > 75:
        signs.append("URL is unusually long")
    if host.count("-") >= 2:
        signs.append("Domain contains several hyphens")
    words = find_words(url, ["login", "verify", "update", "secure", "account", "bank", "free"])
    if words:
        signs.append("Contains words: " + ", ".join(words))
    return signs


def message_signs(text):
    signs = []
    groups = {
        "Creates urgency": ["urgent", "immediately", "expires", "blocked", "suspended"],
        "Asks for sensitive details": ["otp", "pin", "password", "cvv", "kyc"],
        "Talks about money or prizes": ["winner", "prize", "lottery", "cashback", "free", "fee", "deposit"],
    }
    for label, words in groups.items():
        found = find_words(text, words)
        if found:
            signs.append(f"{label}: {', '.join(found)}")
    if re.search(r"(https?://|www\.)", text.lower()):
        signs.append("Contains a link")
    return signs


def transaction_signs(amount, hour, distance_km, new_device, international, failed_attempts):
    # Simple demo thresholds. Change them to match your dataset.
    checks = [
        (amount >= 50000, "High amount"),
        (hour < 5, "Made late at night"),
        (distance_km >= 100, "Far from the usual location"),
        (new_device == 1, "New device"),
        (international == 1, "International transaction"),
        (failed_attempts >= 3, "Several failed attempts"),
    ]
    return [label for matched, label in checks if matched]


def show_signs(signs):
    st.markdown("**Warning signs found**")
    if signs:
        for sign in signs:
            st.write(f"- {sign}")
    else:
        st.write("None of the basic checks matched.")
    st.caption("These are simple rule-based checks. They do not explain how the model decided.")


# ==========================================
# SCAN HISTORY (CURRENT SESSION ONLY)
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


def add_history(module, text, prediction):
    short = re.sub(r"\d{4,}", "****", " ".join(text.split()))[:60]
    if short.startswith(("=", "+", "-", "@")):
        short = "'" + short  # stops spreadsheet apps treating it as a formula
    st.session_state.history.append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Module": module,
        "Input": short,
        "Result": "Flagged" if prediction == 1 else "Not flagged",
    })


def show_history():
    st.markdown("### Your scans in this session")
    history = st.session_state.history
    flagged = sum(row["Result"] == "Flagged" for row in history)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total scans", len(history))
    col2.metric("Flagged", flagged)
    col3.metric("Not flagged", len(history) - flagged)

    percent = flagged / len(history) * 100 if history else 0
    show_ring(percent, f"Flagged scans: {flagged} of {len(history)}", "#D946EF")

    if not history:
        st.info("No scans yet. Open a checker from the sidebar and run your first scan.")
        return

    table = pd.DataFrame(history)
    st.bar_chart(table.groupby(["Module", "Result"]).size().unstack(fill_value=0))
    st.dataframe(table.iloc[::-1], hide_index=True, use_container_width=True)
    st.download_button(
        "Download history (CSV)",
        table.to_csv(index=False),
        file_name="scan_history.csv",
        mime="text/csv",
    )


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
# QR CODE HELPERS
# ==========================================

def decode_qr(data):
    """Return the text inside a QR image, or '' if none can be read."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return ""
    image = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.QRCodeDetector().detectAndDecode(image)[0].strip()


def check_upi(content):
    details = {k: v[0] for k, v in parse_qs(urlparse(content).query).items()}
    st.warning("This is a UPI payment QR. Scanning it and entering your PIN SENDS money; you never need a PIN to receive money.")
    st.text(f"UPI ID : {details.get('pa', 'not given')}\nName   : {details.get('pn', 'not given')}\nAmount : {details.get('am', 'not fixed')}")
    st.caption("The name is written by whoever made the QR. Confirm the name your UPI app shows before paying. "
               "No ML model checks UPI QR codes, so this is not a safety verdict.")


def check_qr(content):
    st.markdown("**QR code contains**")
    st.code(content, language=None)
    if content.lower().startswith("upi:"):
        check_upi(content)
        return
    is_url = bool(re.match(r"(?i)(https?://|www\.)\S+$|[\w-]+(\.[\w-]+)+(/\S*)?$", content))
    model = url_model if is_url else sms_model
    if model is None:
        st.error("Model file not found. Check the models folder.")
        return
    try:
        prediction = int(model.predict([content])[0])
        add_history("QR", content, prediction)
        show_verdict(model, content, prediction, "SUSPICIOUS", "NOT FLAGGED")
        show_signs(url_signs(content) if is_url else message_signs(content))
        st.caption("Academic prototype only. 'Not flagged' does not mean the QR code is safe.")
    except Exception as error:
        st.error(f"Could not analyze this QR code: {error}")


# ==========================================
# CYBER SAFETY ASSISTANT
# ==========================================

SAFETY_GUIDE = [
    (["otp", "pin", "cvv", "password"], "Never share your OTP, PIN, CVV or password with anyone, including callers claiming to be from your bank."),
    (["upi", "qr", "payment", "paytm", "gpay", "phonepe"], "You do not need a UPI PIN or a QR scan to receive money. Check the payee name before paying."),
    (["link", "url", "phishing", "website", "email", "sms"], "Do not open links from unknown messages. Type the official website address yourself."),
    (["job", "offer", "lottery", "prize", "investment"], "Be careful if a job, prize or investment asks for money first or promises very high returns."),
    (["arrest", "police", "courier", "parcel"], "'Digital arrest' is a scam. Police do not arrest people over video calls or ask for money. Disconnect."),
    (["hack", "hacked", "fraud", "lost", "money", "paise", "scam", "scammed"], "If money is lost, call 1930 immediately, tell your bank to block the card or account, and report at cybercrime.gov.in. Change your passwords."),
]


def get_api_key():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY")


def guide_answer(question):
    answers = [text for words, text in SAFETY_GUIDE if find_words(question, words)]
    return "\n\n".join(answers) or (
        "I can help with OTP, UPI/QR, phishing links, job or prize scams, fake police calls "
        "and what to do after a fraud. Try asking with one of these words.")


def ask_assistant(chat, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    reply = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=2000,
        system=("You are a cyber safety assistant for users in India. Answer briefly and simply, "
                "in the user's language. Only discuss online safety and fraud. For financial fraud, "
                "mention helpline 1930 and cybercrime.gov.in. Never ask for OTPs, PINs or passwords."),
        messages=chat[-9:],
    )
    return "".join(block.text for block in reply.content if block.type == "text")


# ==========================================
# NAVIGATION (NO SIDEBAR)
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


def go_to(name):
    st.session_state.page = name


def nav_card(column, icon, title, description, target):
    with column:
        show_card(icon, title, description)
        st.button(f"OPEN {target.upper()}", key=target, on_click=go_to,
                  args=(target,), use_container_width=True)


page = st.session_state.page

if page != "Dashboard":
    st.button("← Back to dashboard", on_click=go_to, args=("Dashboard",))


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
    nav_card(col1, "🔗", "URL Phishing", "Check a website link.", "URL Scanner")
    nav_card(col2, "📩", "SMS / Email", "Check a message for spam.", "SMS / Email Checker")
    col1, col2 = st.columns(2)
    nav_card(col1, "💳", "Transaction Fraud", "Check transaction details.", "Transaction Checker")
    nav_card(col2, "💼", "Fake Job / Offer", "Check a job offer text.", "Fake Job Checker")
    col1, col2 = st.columns(2)
    nav_card(col1, "🔳", "QR Code Scam Detector", "Upload a QR code and check it.", "QR Scanner")
    nav_card(col2, "🤖", "Cyber Safety Assistant", "Ask about online scams.", "Safety Assistant")
    col1, col2, col3 = st.columns(3)
    nav_card(col1, "🧠", "Cyber Quiz", "Test your safety knowledge.", "Cyber Quiz")
    nav_card(col2, "📊", "Model Performance", "See evaluation results.", "Model Performance")
    nav_card(col3, "ℹ️", "About Project", "What this project does.", "About Project")

    st.divider()

    show_history()

    st.divider()

    st.markdown("### Project Technology")

    col1, col2, col3, col4 = st.columns(4)

    col1.info("Python")
    col2.info("Machine Learning")
    col3.info("Scikit-learn")
    col4.info("Streamlit")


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
                    add_history("URL", url.strip(), prediction)
                    show_verdict(url_model, url.strip(), prediction, "PHISHING DETECTED", "NO PHISHING DETECTED")
                    show_signs(url_signs(url.strip()))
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
                    add_history("SMS / Email", message.strip(), prediction)
                    show_verdict(sms_model, message.strip(), prediction, "SUSPICIOUS", "LEGITIMATE")
                    show_signs(message_signs(message))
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
                add_history("Transaction", f"Amount {amount:.2f} at hour {hour}", prediction)
                if prediction == 1:
                    st.error("FRAUD")
                else:
                    st.success("SAFE")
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
                    add_history("Job offer", offer.strip(), prediction)
                    show_verdict(sms_model, offer.strip(), prediction, "SUSPICIOUS", "NOT FLAGGED")
                    st.info("This uses the SMS/message model as a basic text check. It is not a separately trained fake-job detector.")
                    show_signs(message_signs(offer))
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

    The system contains these main modules:
    """)

    st.markdown("""
    1. URL Phishing Detection
    2. SMS / Email Spam Detection
    3. Transaction Fraud Detection
    4. Fake Job / Offer Detection
    5. QR Code Scam Detection
    6. Cyber Safety Assistant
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
# 8. CYBER QUIZ
# ==========================================

elif page == "Cyber Quiz":

    show_heading("CYBER SAFETY QUIZ", "Can you spot the scam?")

    quiz = [
        ("A caller from your 'bank' asks for your OTP. What do you do?",
         ["Share it quickly", "Refuse and call the bank yourself", "Share only half"], 1),
        ("Which link is most suspicious?",
         ["https://www.google.com", "http://192.168.4.7/bank-login", "https://www.wikipedia.org"], 1),
        ("A job offer asks for a registration fee. This is:",
         ["Normal", "A common warning sign of a scam", "A sign of a good company"], 1),
        ("To receive money by UPI, do you need to enter your PIN?",
         ["Yes", "No", "Only for large amounts"], 1),
    ]

    answers = [
        st.radio(question, options, index=None, key=f"quiz{number}")
        for number, (question, options, _) in enumerate(quiz)
    ]

    if st.button("CHECK SCORE", use_container_width=True):
        if None in answers:
            st.warning("Please answer all questions.")
        else:
            score = sum(answer == options[correct]
                        for answer, (_, options, correct) in zip(answers, quiz))
            st.success(f"Your score: {score} / {len(quiz)}")
            for question, options, correct in quiz:
                st.write(f"{question} **{options[correct]}**")
            st.caption("Lost money to online fraud? Call 1930 or visit cybercrime.gov.in.")


# ==========================================
# 9. QR CODE SCAM DETECTOR
# ==========================================

elif page == "QR Scanner":

    show_heading("🔳 QR CODE SCAM DETECTOR", "See what is inside a QR code before you use it.")

    upload = st.file_uploader("Upload QR code image", type=["png", "jpg", "jpeg"])

    if st.button("SCAN QR CODE", use_container_width=True):
        if upload is None:
            st.warning("Please upload a QR code image.")
        else:
            try:
                content = decode_qr(upload.getvalue())
            except ImportError:
                st.error("Install OpenCV first: pip install opencv-python-headless")
            else:
                if content:
                    check_qr(content)
                else:
                    st.warning("Could not read a QR code. Try a clearer, cropped image.")


# ==========================================
# 10. CYBER SAFETY ASSISTANT
# ==========================================

elif page == "Safety Assistant":

    show_heading("🤖 AI CYBER SAFETY ASSISTANT", "Ask about scams and online safety.")

    api_key = get_api_key()
    if api_key:
        st.caption("AI mode: your messages are sent to Anthropic's API. Do not type OTPs, PINs or passwords.")
    else:
        st.caption("Basic guide mode (fixed answers, not AI). Add ANTHROPIC_API_KEY to enable AI answers.")

    chat = st.session_state.setdefault("chat", [])
    for item in chat:
        st.chat_message(item["role"]).write(item["content"])

    question = st.chat_input("Ask your question...")
    if question:
        st.chat_message("user").write(question)
        chat.append({"role": "user", "content": question})
        answer = None
        if api_key:
            try:
                with st.spinner("Thinking..."):
                    answer = ask_assistant(chat, api_key)
            except Exception as error:
                st.warning(f"AI is unavailable ({error}). Showing the basic guide.")
        answer = answer or guide_answer(question)
        st.chat_message("assistant").write(answer)
        chat.append({"role": "assistant", "content": answer})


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
