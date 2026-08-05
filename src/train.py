import pandas as pd
import numpy as np
import pickle

from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from src.preprocessing import (
    clean_text,
    tokenize_text,
    get_sentence_vector
)
df = pd.read_csv("data/fake_job_postings.csv")
df = df[
    [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "fraudulent"
    ]
]
df["text"] = (
    df["title"].fillna("") + " " +
    df["company_profile"].fillna("") + " " +
    df["description"].fillna("") + " " +
    df["requirements"].fillna("") + " " +
    df["benefits"].fillna("")
)
df = df[
    [
        "text",
        "fraudulent"
    ]
]
df["text"] = df["text"].apply(clean_text)

df["tokens"] = df["text"].apply(tokenize_text)

word2vec_model = Word2Vec(
    sentences=df["tokens"],
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=1
)
word2vec_model.save(
    "artifacts/word2vec.model"
)

X = np.array(
    df["tokens"]
    .apply(
        lambda x:
        get_sentence_vector(
            x,
            word2vec_model
        )
    ).tolist()
)
y = df["fraudulent"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
svm_model = SVC(
    kernel="linear",
    class_weight="balanced",
    probability = True,
    C=1.0,
    random_state=42
)
svm_model.fit(X_train,y_train)
pickle.dump(
    svm_model,
    open(
        "artifacts/svm_model.pkl",
        "wb"
    )
)
print("Training Completed Successfully")