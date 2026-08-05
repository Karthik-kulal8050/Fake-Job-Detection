import pickle

from gensim.models import Word2Vec

from src.preprocessing import (
    clean_text,
    tokenize_text,
    get_sentence_vector
)
word2vec_model = Word2Vec.load(
    "artifacts/word2vec.model"
)
svm_model = pickle.load(
    open(
        "artifacts/svm_model.pkl",
        "rb"
    )
)
def predict_job(text):
    text = clean_text(text)
    tokens = tokenize_text(text)
    sentence_vector = get_sentence_vector(
        tokens,
        word2vec_model
    )
    prediction = svm_model.predict([sentence_vector])[0]
    if prediction == 0:
        return "Real Job"
    
    return "Fake Job"
