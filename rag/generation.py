
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.hybrid_retrieval import create_hybrid_retriever

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def generate_answer(question):
    api_key = os.getenv("GOOGLE_API_KEY")
    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in .env")

    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    print("Retrieving relevant information...")

    retriever = create_hybrid_retriever()
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "No relevant information found in the report.", []

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key
    )

    prompt = f"""
You are an investment information assistant.

Answer using ONLY the provided report context.
Do not invent facts or figures.
If the answer is unavailable, say so clearly.
Give a simple and clear answer.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    sources = [
        doc.metadata.get("source", "Unknown source")
        for doc in retrieved_docs
    ]

    answer_text = response.text

    return answer_text, sources


if __name__ == "__main__":
    try:
        question = "What are the major investment outcomes of the summit?"

        answer, sources = generate_answer(question)

        print("\nQuestion:")
        print(question)

        print("\nGemini Answer:")
        print(answer)

        print("\nSources:")
        for source in sources:
            print(source)

    except Exception as error:
        print("Answer generation failed:", error)
