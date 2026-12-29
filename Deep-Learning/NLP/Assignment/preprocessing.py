import re
from pathlib import Path

import contractions
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Use the word lists included with the assignment.
nltk.data.path.insert(0, str(Path(__file__).parent / "nltk_data"))
stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"no", "not", "nor", "never"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", text)
    text = emoji.replace_emoji(text, replace=" ")
    text = contractions.fix(text)

    # Keep the word after a hashtag.
    text = re.sub(r"[^a-z]+", " ", text)
    words = text.split()

    clean_words = []
    for word in words:
        if word not in stop_words:
            clean_words.append(lemmatizer.lemmatize(word))

    return " ".join(clean_words)
