# SMS Spam Detector — Web App

A browser-based frontend for the Spam Detection Using NLP project.

## Run it on your computer

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open Command Prompt / Terminal inside the extracted folder.
4. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the web app:

   ```bash
   streamlit run app.py
   ```

6. Streamlit will open the app in your browser. If it does not, open the
   Local URL shown in the terminal (usually http://localhost:8501).

The first launch needs an internet connection to download the SMS dataset
and NLTK language resources. The model trains automatically and is cached
while the app is running.

## Put it online (Streamlit Community Cloud)

1. Create a GitHub account/repository.
2. Upload `app.py` and `requirements.txt` to the repository.
3. Visit https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose your repository and branch, and set the
   main file path to `app.py`.
5. Deploy. Streamlit will install the packages and launch the app.

## Project details

- Dataset: SMS TSV file from the `justmarkham/pycon-2016-tutorial` GitHub repository.
- Text preprocessing: tokenization, punctuation removal, stopword removal,
  lemmatization and stemming.
- Feature extraction: CountVectorizer (Bag of Words).
- Classifier: Multinomial Naive Bayes.
- Evaluation: accuracy and confusion matrix.

Note: Model confidence is the classifier's predicted probability, not a
guarantee that a message is safe.
