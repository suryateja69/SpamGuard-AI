import re
import pickle
import numpy as np
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, #172554 0%, transparent 35%),
                radial-gradient(circle at bottom right, #134e4a 0%, transparent 35%),
                linear-gradient(135deg, #020617, #0f172a);
            color: #f8fafc;
        }

        .block-container {
            max-width: 1150px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .main-header {
            text-align: center;
            padding: 2rem 1rem 1rem 1rem;
        }

        .main-title {
            font-size: 3.4rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
            background: linear-gradient(90deg, #38bdf8, #2dd4bf);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .subtitle {
            font-size: 1.1rem;
            color: #cbd5e1;
            max-width: 760px;
            margin: auto;
            line-height: 1.7;
        }

        .feature-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.20);
            padding: 1.4rem;
            border-radius: 18px;
            min-height: 165px;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.22);
        }

        .feature-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 0.7rem;
            color: #f8fafc;
        }

        .feature-text {
            color: #cbd5e1;
            line-height: 1.6;
            font-size: 0.95rem;
        }

        .prediction-box-spam {
            background: linear-gradient(
                135deg,
                rgba(127, 29, 29, 0.90),
                rgba(69, 10, 10, 0.92)
            );
            border: 1px solid rgba(248, 113, 113, 0.55);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            margin-top: 1.5rem;
            box-shadow: 0 15px 35px rgba(127, 29, 29, 0.25);
        }

        .prediction-box-safe {
            background: linear-gradient(
                135deg,
                rgba(6, 78, 59, 0.92),
                rgba(2, 44, 34, 0.95)
            );
            border: 1px solid rgba(52, 211, 153, 0.55);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            margin-top: 1.5rem;
            box-shadow: 0 15px 35px rgba(6, 78, 59, 0.25);
        }

        .result-title {
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }

        .result-description {
            color: #e2e8f0;
            font-size: 1rem;
            line-height: 1.6;
        }

        .metric-container {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.20);
            padding: 1rem;
            border-radius: 15px;
            text-align: center;
        }

        .section-title {
            font-size: 1.65rem;
            font-weight: 750;
            margin-top: 2rem;
            margin-bottom: 1rem;
            color: #f1f5f9;
        }

        .footer {
            text-align: center;
            margin-top: 3rem;
            color: #94a3b8;
            font-size: 0.9rem;
            padding-bottom: 1rem;
        }

        div[data-testid="stTextArea"] textarea {
            background-color: rgba(15, 23, 42, 0.92);
            color: #f8fafc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            min-height: 220px;
            font-size: 1rem;
        }

        div[data-testid="stTextArea"] textarea:focus {
            border-color: #38bdf8;
            box-shadow: 0 0 0 1px #38bdf8;
        }

        div.stButton > button {
            width: 100%;
            height: 3.2rem;
            border-radius: 12px;
            border: none;
            font-weight: 700;
            font-size: 1rem;
            color: white;
            background: linear-gradient(90deg, #0284c7, #0f766e);
            transition: all 0.25s ease;
        }

        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(14, 165, 233, 0.25);
        }

        section[data-testid="stSidebar"] {
            background: rgba(2, 6, 23, 0.96);
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }

        hr {
            border-color: rgba(148, 163, 184, 0.18);
        }

        @media (max-width: 768px) {
            .main-title {
                font-size: 2.35rem;
            }

            .subtitle {
                font-size: 1rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# TEXT CLEANING FUNCTION
# Must match the cleaning function used during training
# ---------------------------------------------------------

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"http\\S+|www\\S+", " url ", text)

    text = re.sub(
        r"\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b",
        " emailaddress ",
        text
    )

    text = re.sub(r"[£$€₹]", " money ", text)

    text = re.sub(r"\\b\\d{7,}\\b", " phonenumber ", text)

    text = re.sub(r"\\d+", " number ", text)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"[^a-z\\s]", " ", text)

    text = re.sub(r"\\s+", " ", text).strip()

    return text


# ---------------------------------------------------------
# LOAD SAVED FILES
# ---------------------------------------------------------

@st.cache_resource
def load_project_files():
    with open("spam_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open("tfidf_vectorizer.pkl", "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    try:
        with open("model_metadata.pkl", "rb") as metadata_file:
            metadata = pickle.load(metadata_file)
    except FileNotFoundError:
        metadata = {
            "model_name": "Multinomial Naive Bayes",
            "accuracy": 0.9884,
            "precision": 1.0,
            "recall": 0.9084,
            "f1_score": 0.9520,
            "total_samples": 5169
        }

    return model, vectorizer, metadata


try:
    model, vectorizer, metadata = load_project_files()
except FileNotFoundError:
    st.error(
        "Required model files were not found. Make sure spam_model.pkl, "
        "tfidf_vectorizer.pkl and model_metadata.pkl are in the same folder "
        "as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the project files: {error}")
    st.stop()


# ---------------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------------

def predict_message(message):
    cleaned_message = clean_text(message)

    transformed_message = vectorizer.transform([cleaned_message])

    prediction = int(model.predict(transformed_message)[0])

    confidence = None
    spam_score = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed_message)[0]

        confidence = float(np.max(probabilities))

        if len(probabilities) > 1:
            spam_score = float(probabilities[1])

    elif hasattr(model, "decision_function"):
        decision_score = float(
            model.decision_function(transformed_message)[0]
        )

        spam_score = float(
            1 / (1 + np.exp(-decision_score))
        )

        confidence = max(spam_score, 1 - spam_score)

    return prediction, confidence, spam_score, cleaned_message


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("## 📧 SpamGuard AI")

    st.markdown(
        """
        SpamGuard AI analyzes message content and predicts whether it is:

        - **Legitimate**
        - **Spam**
        """
    )

    st.divider()

    st.markdown("### Model Information")

    st.write(
        "**Model:**",
        metadata.get(
            "model_name",
            "Multinomial Naive Bayes"
        )
    )

    st.write(
        "**Dataset records:**",
        metadata.get("total_samples", 5169)
    )

    st.write(
        "**Accuracy:**",
        f"{metadata.get('accuracy', 0.9884) * 100:.2f}%"
    )

    st.write(
        "**Precision:**",
        f"{metadata.get('precision', 1.0) * 100:.2f}%"
    )

    st.write(
        "**Recall:**",
        f"{metadata.get('recall', 0.9084) * 100:.2f}%"
    )

    st.write(
        "**F1 Score:**",
        f"{metadata.get('f1_score', 0.9520) * 100:.2f}%"
    )

    st.divider()

    st.caption(
        "Built using Python, Scikit-learn, TF-IDF and Streamlit."
    )


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <div class="main-title">SpamGuard AI</div>
        <div class="subtitle">
            An intelligent machine learning application that detects spam
            messages using Natural Language Processing and TF-IDF text
            classification.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        label="Accuracy",
        value=f"{metadata.get('accuracy', 0.9884) * 100:.2f}%"
    )

with metric2:
    st.metric(
        label="Precision",
        value=f"{metadata.get('precision', 1.0) * 100:.2f}%"
    )

with metric3:
    st.metric(
        label="Recall",
        value=f"{metadata.get('recall', 0.9084) * 100:.2f}%"
    )

with metric4:
    st.metric(
        label="F1 Score",
        value=f"{metadata.get('f1_score', 0.9520) * 100:.2f}%"
    )


# ---------------------------------------------------------
# MESSAGE ANALYZER
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">Analyze a Message</div>',
    unsafe_allow_html=True
)

message = st.text_area(
    "Enter an email or SMS message",
    placeholder=(
        "Example: Congratulations! You have won a free cash prize. "
        "Click the link now to claim your reward."
    ),
    label_visibility="collapsed"
)

button_column1, button_column2 = st.columns([3, 1])

with button_column1:
    analyze_button = st.button(
        "Analyze Message",
        use_container_width=True
    )

with button_column2:
    clear_button = st.button(
        "Clear",
        use_container_width=True
    )

if clear_button:
    st.rerun()


# ---------------------------------------------------------
# PREDICTION RESULT
# ---------------------------------------------------------

if analyze_button:
    if not message.strip():
        st.warning(
            "Please enter a message before starting the analysis."
        )

    elif len(message.strip()) < 3:
        st.warning(
            "Please enter a longer message for reliable analysis."
        )

    else:
        prediction, confidence, spam_score, cleaned_message = (
            predict_message(message)
        )

        if prediction == 1:
            st.markdown(
                """
                <div class="prediction-box-spam">
                    <div class="result-title">Spam Message Detected</div>
                    <div class="result-description">
                        This message contains patterns commonly associated
                        with spam, promotions, suspicious rewards or
                        misleading communication.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.markdown(
                """
                <div class="prediction-box-safe">
                    <div class="result-title">Legitimate Message</div>
                    <div class="result-description">
                        This message appears to be legitimate and does not
                        contain strong spam-related patterns.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("### Analysis Details")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Prediction",
                "Spam" if prediction == 1 else "Legitimate"
            )

        with result_col2:
            if confidence is not None:
                st.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%"
                )
            else:
                st.metric(
                    "Confidence",
                    "Not available"
                )

        with result_col3:
            if spam_score is not None:
                st.metric(
                    "Spam Probability",
                    f"{spam_score * 100:.2f}%"
                )
            else:
                st.metric(
                    "Spam Probability",
                    "Not available"
                )

        if spam_score is not None:
            st.markdown("#### Spam Risk Level")

            st.progress(
                min(max(float(spam_score), 0.0), 1.0)
            )

            if spam_score >= 0.80:
                st.error(
                    "High spam risk: avoid clicking unknown links or "
                    "sharing personal information."
                )

            elif spam_score >= 0.50:
                st.warning(
                    "Moderate spam risk: verify the sender before responding."
                )

            else:
                st.success(
                    "Low spam risk: the message is likely legitimate."
                )

        with st.expander("View processed text"):
            st.write(cleaned_message)


# ---------------------------------------------------------
# EXAMPLE MESSAGES
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">Example Messages</div>',
    unsafe_allow_html=True
)

example1, example2 = st.columns(2)

with example1:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">Spam Example</div>
            <div class="feature-text">
                Congratulations! You have won a free mobile phone.
                Click the link now to claim your prize.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with example2:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">Legitimate Example</div>
            <div class="feature-text">
                Hi Surya, the machine learning project review meeting
                is scheduled tomorrow at 10 AM.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# PROJECT WORKFLOW
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">How SpamGuard AI Works</div>',
    unsafe_allow_html=True
)

workflow1, workflow2, workflow3 = st.columns(3)

with workflow1:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">1. Text Processing</div>
            <div class="feature-text">
                The input message is converted to lowercase and cleaned
                by handling URLs, email addresses, numbers, currency
                symbols and unnecessary characters.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with workflow2:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">2. TF-IDF Conversion</div>
            <div class="feature-text">
                The cleaned text is transformed into numerical features
                using TF-IDF with unigram and bigram text patterns.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with workflow3:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">3. ML Prediction</div>
            <div class="feature-text">
                The trained Multinomial Naive Bayes model analyzes the
                message features and classifies the input as spam or
                legitimate.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# DISCLAIMER
# ---------------------------------------------------------

st.info(
    "SpamGuard AI is an educational machine learning project. "
    "Predictions should be treated as supportive analysis and not as "
    "a complete replacement for email security systems."
)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="footer">
        SpamGuard AI · InternPe Task 5 · Developed by Surya Teja
    </div>
    """,
    unsafe_allow_html=True
)
