
import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.hybrid_retrieval import create_hybrid_retriever

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def generate_answer(question):

    # Validate question
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a valid question.")

    # Load API configuration
    api_key = os.getenv("GOOGLE_API_KEY")

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Check your .env file."
        )

    # Step 1: Retrieve documents
    try:
        logger.info("Retrieving relevant information...")

        retriever = create_hybrid_retriever()
        retrieved_docs = retriever.invoke(question)

    except Exception as error:
        logger.exception("Document retrieval failed.")
        raise RuntimeError(
            "Unable to retrieve documents. Please try again."
        ) from error

    if not retrieved_docs:
        return "No relevant information found in the report.", []

    # Step 2: Prepare context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    if not context.strip():
        return "Retrieved documents contain no usable information.", []

    # Step 3: Initialize Gemini
    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            max_retries=2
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

        # Step 4: Generate answer
        logger.info("Generating answer using Gemini...")

        response = llm.invoke(prompt)

        answer_text = response.text

        if not answer_text or not answer_text.strip():
            raise RuntimeError("Gemini returned an empty response.")

    except Exception as error:
        logger.exception("Gemini API request failed.")
        raise RuntimeError(
            "Unable to generate an answer. "
            "Please check your internet connection or try again later."
        ) from error

    # Step 5: Collect source documents
    sources = list(dict.fromkeys(
        doc.metadata.get("source", "Unknown source")
        for doc in retrieved_docs
    ))

    logger.info("Answer generated successfully.")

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
        print("\nAnswer generation failed:", error)
