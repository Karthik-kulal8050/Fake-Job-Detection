import re
import numpy as np
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt")
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    return text


def tokenize_text(text):

    tokens = word_tokenize(text)

    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    return tokens


def get_sentence_vector(tokens, word2vec_model):

    vectors = []

    for word in tokens:

        if word in word2vec_model.wv:

            vectors.append(
                word2vec_model.wv[word]
            )

    if len(vectors) == 0:

        return np.zeros(
            word2vec_model.vector_size
        )

    return np.mean(vectors, axis=0)