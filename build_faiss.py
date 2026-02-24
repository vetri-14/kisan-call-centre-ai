import os
import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
import faiss

DATA_PATH = "data/clean_kcc.csv"
INDEX_PATH = "embeddings/faiss_index.index"
META_PATH = "embeddings/meta.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"

os.makedirs("embeddings", exist_ok=True)

def main():
    # Load data
    df = pd.read_csv(DATA_PATH)
    if not {'Question', 'Answer'}.issubset(df.columns):
        raise ValueError(f"CSV must have 'Question' and 'Answer' columns. Found: {df.columns}")
    questions = df['Question'].astype(str).tolist()
    answers = df['Answer'].astype(str).tolist()

    # Embed questions
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(questions, show_progress_bar=True, convert_to_numpy=True)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
    print(f"FAISS index written to {INDEX_PATH}")

    # Save meta (list of dicts)
    meta = [{"question": q, "answer": a} for q, a in zip(questions, answers)]
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)
    print(f"Meta written to {META_PATH}")

if __name__ == "__main__":
    main()
