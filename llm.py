import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
API_URL = "https://api-inference.huggingface.co/models/declare-lab/flan-alpaca-xl"

headers = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

def generate_answer(context, query):

    prompt = f"""
You are an agricultural expert assistant.

Use the context below to answer clearly and practically.

Context:
{context}

Question:
{query}

Provide step-by-step guidance for farmers.
"""

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 300,
            "temperature": 0.3
        }
    }

    response = requests.post(API_URL, headers=headers, json=payload)

    result = response.json()

    return result[0]["generated_text"]