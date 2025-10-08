import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import pipeline
import pickle
import re
import os

@st.cache_resource
def load_models():
    """Load or create the fake news classifier and summarizer models"""
    # Load saved model if available
    if os.path.exists('fake_news_model.pkl') and os.path.exists('vectorizer.pkl'):
        with open('fake_news_model.pkl', 'rb') as f:
            classifier = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
    else:
        # Train with Kaggle dataset
        classifier, vectorizer = train_with_kaggle_data()

    # Load summarizer (if available)
    try:
        summarizer = pipeline('summarization', model='sshleifer/distilbart-cnn-12-6', device=-1)
    except Exception:
        summarizer = None
    return (classifier, vectorizer), summarizer


def train_with_kaggle_data():
    """Train model using the Kaggle fake news dataset"""
    fake_path = 'fake news/Fake.csv'
    true_path = 'fake news/True.csv'

    # Check dataset files
    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        st.error(f"Dataset files not found at {fake_path} and {true_path}")
        st.stop()

    # Load data
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    fake_df['label'] = 0
    true_df['label'] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)

    texts = df['text'].fillna('').tolist()
    labels = df['label'].tolist()

    # Optional sampling for speed
    if len(texts) > 10000:
        texts, _, labels, _ = train_test_split(
            texts, labels,
            train_size=10000,
            stratify=labels,
            random_state=42
        )

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Train classifier
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(X_train_tfidf, y_train)

    # Save models
    with open('fake_news_model.pkl', 'wb') as f:
        pickle.dump(classifier, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    return classifier, vectorizer


def clean_text(text):
    """Clean and preprocess text"""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?]', '', text)
    return text.lower().strip()


def predict_fake_news(model, text):
    """Predict if the input news article is fake or real"""
    classifier, vectorizer = model
    cleaned = clean_text(text)
    vect = vectorizer.transform([cleaned])
    pred = classifier.predict(vect)[0]
    prob = classifier.predict_proba(vect)[0][pred]
    label = 'REAL' if pred == 1 else 'FAKE'
    return label, prob


def generate_summary(summarizer, text):
    """Generate a concise summary of the article"""
    if not summarizer or len(text.split()) < 50:
        return 'No summary available.'
    try:
        # Summarize first 1000 chars
        text_clip = text[:1000]
        summary = summarizer(text_clip, max_length=80, min_length=10, do_sample=False)
        return summary[0]['summary_text']
    except Exception:
        return 'Summary generation failed.'
