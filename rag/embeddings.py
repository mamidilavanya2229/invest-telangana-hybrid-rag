
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_embeddings():
    api_key = os.getenv("GOOGLE_API_KEY")
    model = os.getenv(
        "EMBEDDING_MODEL",
        "models/gemini-embedding-001"
    )

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Check your .env file."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key
    )

    return embeddings


if __name__ == "__main__":
    try:
        embedding_model = get_embeddings()

        test_vector = embedding_model.embed_query(
            "Invest Telangana Global Summit 2026"
        )

        print("Gemini embeddings initialized successfully!")
        print("Vector dimensions:", len(test_vector))
        print("First 5 values:", test_vector[:5])

    except Exception as error:
        print("Embedding failed:", error)
