import json
import os
import pickle
from pathlib import Path

import streamlit as st

os.environ["USE_TF"] = "0"
models = Path(__file__).parent / "saved_models"


@st.cache_resource
def load_keras(name):
    from tensorflow.keras.models import load_model

    model = load_model(models / (name.lower() + "_model.keras"), compile=False)
    with open(models / "keras_tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)
    with open(models / "sequence_config.json") as file:
        max_len = json.load(file)["max_len"]
    return model, tokenizer, max_len


def predict_keras(text, name):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from preprocessing import clean_text

    model, tokenizer, max_len = load_keras(name)
    words = clean_text(text)
    if not words:
        st.warning("Please add some words to the tweet.")
        st.stop()

    sequence = tokenizer.texts_to_sequences([words])
    padded = pad_sequences(sequence, maxlen=max_len)
    return model.predict(padded, verbose=0)[0]


@st.cache_resource
def load_bert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    folder = models / "bert_sentiment_model"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    return model, tokenizer


def predict_bert(text):
    import torch

    model, tokenizer = load_bert()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        scores = model(**inputs).logits
        return torch.softmax(scores, dim=1)[0].numpy()


st.set_page_config(page_title="Tweet sentiment", page_icon="💬")
st.title("Tweet sentiment")
st.caption("Compare three models trained on COVID-19 tweets.")

text = st.text_area("Tweet", placeholder="Enter a tweet or a sentence")
left, right = st.columns([2, 1], vertical_alignment="bottom")
name = left.selectbox("Model", ["LSTM", "RNN", "DistilBERT"])
predict = right.button("Predict", type="primary", width="stretch")

if predict:
    if not text.strip():
        st.warning("Enter a tweet first.")
        st.stop()

    with st.spinner("Reading the tweet..."):
        if name == "DistilBERT":
            probabilities = predict_bert(text)
        else:
            probabilities = predict_keras(text, name)

    with open(models / "label_encoder.pkl", "rb") as file:
        labels = pickle.load(file).classes_

    best = probabilities.argmax()
    st.divider()
    left, right = st.columns(2)
    left.metric("Predicted sentiment", labels[best])
    right.metric("Confidence", f"{probabilities[best]:.1%}")

    st.subheader("Class probabilities")
    for label, probability in zip(labels, probabilities):
        st.progress(float(probability), text=f"{label}   {probability:.2%}")
