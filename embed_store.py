import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("data/kcc_qa_pairs.json") as f:
    qa_pairs = json.load(f)

texts = [item['Question'] + " " + item['Answer'] for item in qa_pairs]

embeddings = model.encode(texts)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index, "embeddings/faiss_index.index")

with open("embeddings/meta.pkl", "wb") as f:
    pickle.dump(qa_pairs, f)

print("Embeddings stored successfully.")