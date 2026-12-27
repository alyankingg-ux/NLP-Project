
# ==========================================
# SMS SPAM DETECTION PROJECT
# Backend using Python Flask and Machine Learning
# ==========================================

# Import Flask for creating the web application
from flask import Flask, render_template, request

# Import Pandas for dataset handling
import pandas as pd

# Import NLTK for Natural Language Processing
import nltk

# Import NLTK preprocessing tools
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Import Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Import evaluation metrics
from sklearn.metrics import accuracy_score, confusion_matrix


# ==========================================
# 1. CREATE FLASK APPLICATION
# ==========================================

app = Flask(__name__)


# ==========================================
# 2. DOWNLOAD NLTK RESOURCES
# ==========================================

# Download resources required for text preprocessing
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)


# Load English stopwords
stop_words = set(stopwords.words("english"))

# Initialize stemming and lemmatization tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# ==========================================
# 3. TEXT PREPROCESSING FUNCTION
# ==========================================

def clean_text(text):

    # Convert text into lowercase and tokenize it
    words = word_tokenize(str(text).lower())

    # Remove punctuation and special characters
    words = [word for word in words if word.isalnum()]

    # Remove common English stopwords
    words = [word for word in words if word not in stop_words]

    # Convert words into their dictionary base form
    words = [lemmatizer.lemmatize(word) for word in words]

    # Reduce words to their root form using stemming
    words = [stemmer.stem(word) for word in words]

    # Join cleaned words into a single sentence
    return " ".join(words)


# ==========================================
# 4. LOAD SMS DATASET
# ==========================================

# Dataset URL from GitHub
dataset_url = (
    "https://raw.githubusercontent.com/justmarkham/"
    "pycon-2016-tutorial/master/data/sms.tsv"
)

# Read the SMS dataset
data = pd.read_csv(
    dataset_url,
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Keep only HAM and SPAM messages
data = data[data["label"].isin(["ham", "spam"])].copy()


# ==========================================
# 5. DATASET INFORMATION
# ==========================================

# Count total, HAM and SPAM messages
total_messages = len(data)

ham_count = int((data["label"] == "ham").sum())

spam_count = int((data["label"] == "spam").sum())


# ==========================================
# 6. APPLY TEXT PREPROCESSING
# ==========================================

# Clean all messages in the dataset
data["clean_message"] = data["message"].apply(clean_text)


# ==========================================
# 7. SPLIT DATASET INTO TRAINING AND TESTING
# ==========================================

# Separate input messages and output labels
X = data["clean_message"]
y = data["label"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 8. BAG OF WORDS (TEXT TO NUMBERS)
# ==========================================

# Create CountVectorizer to convert words into numerical features
vectorizer = CountVectorizer()

# Learn vocabulary and convert training messages into numbers
X_train_numbers = vectorizer.fit_transform(X_train)

# Convert testing messages using the same vocabulary
X_test_numbers = vectorizer.transform(X_test)


# ==========================================
# 9. TRAIN NAIVE BAYES MODEL
# ==========================================

# Create Multinomial Naive Bayes classifier
model = MultinomialNB()

# Train the model using training data
model.fit(X_train_numbers, y_train)


# ==========================================
# 10. MODEL EVALUATION
# ==========================================

# Predict labels for testing messages
predictions = model.predict(X_test_numbers)

# Calculate model accuracy
accuracy = accuracy_score(y_test, predictions) * 100

# Generate confusion matrix
# Order: HAM first, SPAM second
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["ham", "spam"]
)


# ==========================================
# 11. EXAMPLE MESSAGE PREDICTIONS
# ==========================================

# Example spam message
spam_example = "Congratulations! You won a free prize. Call now!"

# Example normal message
ham_example = "Are we meeting for class tomorrow?"

# Clean example messages
spam_cleaned = clean_text(spam_example)
ham_cleaned = clean_text(ham_example)

# Convert example messages into numerical features
spam_numbers = vectorizer.transform([spam_cleaned])
ham_numbers = vectorizer.transform([ham_cleaned])

# Predict example messages
spam_prediction = model.predict(spam_numbers)[0]
ham_prediction = model.predict(ham_numbers)[0]

# Convert predictions into readable labels
spam_example_result = (
    "SPAM" if spam_prediction == "spam" else "NOT SPAM"
)

ham_example_result = (
    "SPAM" if ham_prediction == "spam" else "NOT SPAM"
)


# ==========================================
# 12. HOMEPAGE ROUTE
# ==========================================

@app.route("/")
def home():

    # Display homepage with project statistics
    return render_template(
        "index.html",
        accuracy=round(accuracy, 2),
        total_messages=total_messages,
        ham_count=ham_count,
        spam_count=spam_count,
        matrix=matrix,
        spam_example_result=spam_example_result,
        ham_example_result=ham_example_result
    )


# ==========================================
# 13. SMS PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    # Get message entered by the user
    message = request.form.get("message", "").strip()

    # Check if message is empty
    if not message:

        return render_template(
            "index.html",
            error="Please enter a message.",
            accuracy=round(accuracy, 2),
            total_messages=total_messages,
            ham_count=ham_count,
            spam_count=spam_count,
            matrix=matrix,
            spam_example_result=spam_example_result,
            ham_example_result=ham_example_result
        )

    # Clean the user's SMS message
    cleaned_message = clean_text(message)

    # Convert cleaned text into numerical features
    numbers = vectorizer.transform([cleaned_message])

    # Predict whether the message is SPAM or HAM
    prediction = model.predict(numbers)[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba(numbers)[0]

    # Find confidence of the predicted class
    classes = list(model.classes_)

    confidence = (
        probabilities[classes.index(prediction)] * 100
    )

    # Convert prediction into readable output
    result = "SPAM" if prediction == "spam" else "NOT SPAM"

    # Send prediction and project statistics to HTML page
    return render_template(
        "index.html",
        result=result,
        confidence=round(confidence, 2),
        message=message,
        accuracy=round(accuracy, 2),
        total_messages=total_messages,
        ham_count=ham_count,
        spam_count=spam_count,
        matrix=matrix,
        spam_example_result=spam_example_result,
        ham_example_result=ham_example_result
    )


# ==========================================
# 14. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    # Start local web server
    app.run(debug=True)
