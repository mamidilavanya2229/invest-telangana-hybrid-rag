
from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.ingestion import load_document, split_documents
from rag.embeddings import get_embeddings


BASE_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def create_vector_store():
    print("Loading document...")

    documents = load_document()
    chunks = split_documents(documents)

    print("\nInitializing Gemini embeddings...")

    embeddings = get_embeddings()

    print("\nCreating FAISS vector database...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(VECTORSTORE_DIR))

    print("\nFAISS vector database created successfully!")
    print("Stored chunks:", len(chunks))
    print("Saved location:", VECTORSTORE_DIR)

    return vector_store


if __name__ == "__main__":
    try:
        create_vector_store()

    except Exception as error:
        print("Vector database creation failed:", error)
