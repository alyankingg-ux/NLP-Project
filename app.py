import streamlit as st
import pandas as pd
import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered"
)

# Download NLTK resources needed by the text-cleaning function.
@st.cache_resource
def prepare_nltk():
    for item in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(item, quiet=True)
    return (
        set(stopwords.words("english")),
        WordNetLemmatizer(),
        PorterStemmer()
    )

stop_words, lemmatizer, stemmer = prepare_nltk()

def clean_text(text):
    words = word_tokenize(str(text).lower())
    words = [w for w in words if w.isalnum()]
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)

@st.cache_resource
def train_model():
    dataset_url = (
        "https://raw.githubusercontent.com/justmarkham/"
        "pycon-2016-tutorial/master/data/sms.tsv"
    )
    data = pd.read_csv(
        dataset_url, sep="\t", header=None,
        names=["label", "message"]
    )
    data = data[data["label"].isin(["ham", "spam"])].copy()
    data["clean_message"] = data["message"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_message"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    vectorizer = CountVectorizer()
    train_numbers = vectorizer.fit_transform(X_train)
    test_numbers = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(train_numbers, y_train)

    predictions = model.predict(test_numbers)
    accuracy = accuracy_score(y_test, predictions) * 100
    matrix = confusion_matrix(
        y_test, predictions, labels=["ham", "spam"]
    )
    return model, vectorizer, data, accuracy, matrix

st.markdown("""
<style>
    .main {max-width: 850px;}
    .hero {
        padding: 1.4rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #101d35, #173d58);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .3rem;}
    .hero p {color: #d8e8f5; margin-bottom: 0;}
    .result {
        padding: 1rem 1.2rem;
        border-radius: 14px;
        border: 1px solid #d6dce5;
        margin-top: 1rem;
    }
    .small-note {color: #64748b; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🛡️ SMS Spam Detector</h1>
  <p>Natural Language Processing project · Check whether a message is spam or genuine</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading the SMS dataset and training the model..."):
    try:
        model, vectorizer, data, accuracy, matrix = train_model()
    except Exception as e:
        st.error("The model could not load. Check your internet connection and try again.")
        st.caption(f"Technical details: {e}")
        st.stop()

st.success("Model is ready. Enter a message below.")

tab_check, tab_info = st.tabs(["Check a message", "About the project"])

with tab_check:
    message = st.text_area(
        "Enter or paste an SMS message",
        placeholder="Example: Congratulations! You have won a free prize. Click here...",
        height=140
    )

    if st.button("Analyze message", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Please type a message first.")
        else:
            cleaned = clean_text(message)
            numbers = vectorizer.transform([cleaned])
            prediction = model.predict(numbers)[0]
            probabilities = model.predict_proba(numbers)[0]
            classes = list(model.classes_)
            confidence = float(probabilities[classes.index(prediction)]) * 100

            if prediction == "spam":
                st.markdown(
                    f'<div class="result"><h3>🚨 SPAM MESSAGE</h3>'
                    f'<p>This message was classified as unwanted or suspicious.</p>'
                    f'<b>Model confidence: {confidence:.2f}%</b></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="result"><h3>✅ NOT SPAM (HAM)</h3>'
                    f'<p>This message was classified as a normal message.</p>'
                    f'<b>Model confidence: {confidence:.2f}%</b></div>',
                    unsafe_allow_html=True
                )
            with st.expander("See how the message was cleaned"):
                st.write(cleaned if cleaned else "(No words remained after cleaning.)")
            st.caption("A prediction is not a guarantee. Always use your judgement with suspicious messages.")

    st.markdown("**Try an example:**")
    c1, c2 = st.columns(2)
    if c1.button("Load spam example"):
        st.session_state["example"] = "Congratulations! You won a free prize. Call now to claim."
        st.rerun()
    if c2.button("Load normal example"):
        st.session_state["example"] = "Are we meeting for class tomorrow?"
        st.rerun()
    if "example" in st.session_state:
        st.info(f"Example: {st.session_state['example']}")
        if st.button("Analyze this example"):
            sample = st.session_state["example"]
            nums = vectorizer.transform([clean_text(sample)])
            pred = model.predict(nums)[0]
            probs = model.predict_proba(nums)[0]
            conf = float(probs[list(model.classes_).index(pred)]) * 100
            st.write(f"**Prediction:** {'SPAM' if pred == 'spam' else 'NOT SPAM (HAM)'}")
            st.write(f"**Model confidence:** {conf:.2f}%")

with tab_info:
    st.subheader("How this project works")
    st.write(
        "The project uses Natural Language Processing (NLP) to clean SMS text, "
        "converts words into numbers with Bag of Words, and uses a Naive Bayes "
        "classifier to predict whether a message is spam or ham."
    )
    st.markdown("**Main steps**")
    st.markdown("""
    1. Load the labelled SMS dataset.
    2. Clean text: lowercase, tokenize, remove punctuation and stopwords.
    3. Apply lemmatization and stemming.
    4. Convert text into word counts using CountVectorizer (Bag of Words).
    5. Train a Multinomial Naive Bayes model.
    6. Predict whether a new message is spam or ham.
    """)
    st.subheader("Dataset")
    counts = data["label"].value_counts()
    a, b, c = st.columns(3)
    a.metric("Total messages", f"{len(data):,}")
    b.metric("HAM messages", f"{int(counts.get('ham', 0)):,}")
    c.metric("SPAM messages", f"{int(counts.get('spam', 0)):,}")
    st.caption("Dataset: SMS Spam Collection TSV, loaded from the GitHub tutorial data URL in the source code.")
    st.markdown("[Open dataset source](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv)")
    st.subheader("Model evaluation")
    st.metric("Test accuracy", f"{accuracy:.2f}%")
    st.write("Confusion matrix (rows = actual, columns = predicted; order: HAM, SPAM)")
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual HAM", "Actual SPAM"],
            columns=["Predicted HAM", "Predicted SPAM"]
        ),
        use_container_width=True
    )

st.divider()
st.markdown(
    '<p class="small-note">Student NLP project demonstration · '
    'Built with Python, Streamlit, NLTK and scikit-learn</p>',
    unsafe_allow_html=True
)
