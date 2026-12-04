import string
from datetime import datetime

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🧠",
    layout="centered",
)

# -----------------------------------
# STYLING
# -----------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 760px;}
    .hero {
        text-align: center;
        padding: 1.4rem 1rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 2.2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    .result-card {
        text-align: center;
        padding: 1.6rem 1rem;
        border-radius: 18px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 6px 18px rgba(0,0,0,.25);
    }
    .result-card .emoji {font-size: 3.6rem; line-height: 1;}
    .result-card .label {font-size: 1.9rem; font-weight: 700; margin-top: .3rem;}
    .result-card .conf {font-size: 1rem; opacity: .95;}
    div.stButton > button {border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------
# EMOTION THEMES
# -----------------------------------
EMOTION_STYLE = {
    "joy": ("😄", "#f5a623", "#f76b1c"),
    "sadness": ("😢", "#3a7bd5", "#3a6073"),
    "anger": ("😠", "#e52d27", "#b31217"),
    "fear": ("😨", "#7f00ff", "#4b0082"),
    "love": ("❤️", "#ee0979", "#ff6a00"),
    "surprise": ("😲", "#11998e", "#38ef7d"),
}
DEFAULT_STYLE = ("🙂", "#636e72", "#2d3436")

EXAMPLES = [
    "I am not happy today",
    "I feel so excited about my new job",
    "I am really scared of the dark",
    "I can't stand the way he talks to me",
    "I love spending time with my family",
    "I never expected to win this prize",
]

# -----------------------------------
# LOAD MODEL FILES
# -----------------------------------
@st.cache_resource
def load_models():
    model = joblib.load("emotion_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    emotion_mapping = joblib.load("emotion_mapping.pkl")
    return model, vectorizer, emotion_mapping


try:
    model, vectorizer, emotion_mapping = load_models()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

reverse_mapping = {value: key for key, value in emotion_mapping.items()}

# -----------------------------------
# TEXT PREPROCESSING (must match training)
# -----------------------------------
@st.cache_resource
def setup_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    sw = set(stopwords.words("english"))
    for w in ("not", "no", "nor", "never"):
        sw.discard(w)
    return sw


stop_words = setup_nltk()


def handle_negation(words):
    out, i = [], 0
    while i < len(words):
        if words[i] in ("not", "no", "never") and i + 1 < len(words):
            out.append(words[i] + "_" + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out


def preprocess_text(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans("", "", string.punctuation))
    txt = "".join(c for c in txt if not c.isdigit())
    txt = "".join(c for c in txt if c.isascii())
    words = word_tokenize(txt)
    cleaned = [w for w in words if w not in stop_words]
    cleaned = handle_negation(cleaned)
    return " ".join(cleaned)


def predict(text):
    cleaned = preprocess_text(text)
    if not cleaned.strip():
        return cleaned, None
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    labels = [reverse_mapping[c] for c in model.classes_]
    df = (
        pd.DataFrame({"Emotion": [l.capitalize() for l in labels], "Probability": probs * 100})
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    return cleaned, df


# -----------------------------------
# SESSION STATE
# -----------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "user_text" not in st.session_state:
    st.session_state.user_text = ""


def set_example(text):
    st.session_state.user_text = text


def clear_text():
    st.session_state.user_text = ""


# -----------------------------------
# SIDEBAR
# -----------------------------------
with st.sidebar:
    st.header("⚙️ Options")
    show_processed = st.toggle("Show processed text", value=False)
    show_all = st.toggle("Show all emotion probabilities", value=True)
    st.divider()
    st.subheader("About")
    st.write(
        "Emotion Detector uses TF-IDF features with a Logistic Regression "
        "model trained on labelled text to predict the emotion in a sentence."
    )
    st.write("**Emotions:** " + ", ".join(e.capitalize() for e in emotion_mapping))
    st.divider()
    if st.session_state.history:
        if st.button("🗑️ Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()

# -----------------------------------
# HEADER
# -----------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🧠 Emotion Detector</h1>
        <p>Type a sentence and find out which emotion it expresses.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_history = st.tabs(["🔍 Predict", "🕘 History"])

# -----------------------------------
# PREDICT TAB
# -----------------------------------
with tab_predict:
    st.text_area(
        "Write something here:",
        key="user_text",
        placeholder="Example: I am not happy today...",
        height=130,
    )

    c1, c2 = st.columns([3, 1])
    predict_clicked = c1.button("Predict Emotion", type="primary", use_container_width=True)
    c2.button("Clear", on_click=clear_text, use_container_width=True)

    with st.expander("💡 Try an example"):
        cols = st.columns(2)
        for idx, ex in enumerate(EXAMPLES):
            cols[idx % 2].button(
                ex, key=f"ex_{idx}", on_click=set_example, args=(ex,), use_container_width=True
            )

    if predict_clicked:
        text = st.session_state.user_text
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    cleaned, result = predict(text)

                if result is None:
                    st.warning("No meaningful words found. Try a longer sentence.")
                else:
                    top = result.iloc[0]
                    emotion = top["Emotion"].lower()
                    conf = top["Probability"]
                    emoji, c_from, c_to = EMOTION_STYLE.get(emotion, DEFAULT_STYLE)

                    st.markdown(
                        f"""
                        <div class="result-card" style="background: linear-gradient(135deg, {c_from}, {c_to});">
                            <div class="emoji">{emoji}</div>
                            <div class="label">{emotion.capitalize()}</div>
                            <div class="conf">Confidence: {conf:.2f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if conf < 40:
                        st.info("The model is not very confident about this prediction.")

                    if show_processed:
                        st.write("**Processed text:**")
                        st.code(cleaned)

                    if show_all:
                        st.write("**Emotion probabilities**")
                        st.bar_chart(result.set_index("Emotion")["Probability"])
                        st.dataframe(
                            result.assign(Probability=result["Probability"].map("{:.2f}%".format)),
                            hide_index=True,
                            use_container_width=True,
                        )

                    st.session_state.history.insert(
                        0,
                        {
                            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Text": text.strip(),
                            "Emotion": emotion.capitalize(),
                            "Confidence (%)": round(conf, 2),
                        },
                    )
            except Exception as e:
                st.error(f"Prediction Error: {e}")

# -----------------------------------
# HISTORY TAB
# -----------------------------------
with tab_history:
    if not st.session_state.history:
        st.info("No predictions yet. Your results will appear here.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, hide_index=True, use_container_width=True)

        st.write("**Emotion count**")
        st.bar_chart(hist_df["Emotion"].value_counts())

        st.download_button(
            "⬇️ Download history (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="emotion_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

# -----------------------------------
# FOOTER
# -----------------------------------
st.divider()
st.caption("Developed using Python, NLTK, Scikit-learn and Streamlit.")
st.caption("Emotion Detector | Developed by Ronit")