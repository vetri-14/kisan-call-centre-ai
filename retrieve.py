import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("embeddings/faiss_index.index")

with open("embeddings/meta.pkl", "rb") as f:
    meta = pickle.load(f)

def retrieve(query, k=3):
    query_vector = model.encode([query])
    D, I = index.search(np.array(query_vector), k)

    results = []
    for idx in I[0]:
        results.append(meta[idx])

    return results