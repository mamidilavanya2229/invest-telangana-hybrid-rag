
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from rag.ingestion import load_document, split_documents
from rag.embeddings import get_embeddings


BASE_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def create_retrievers():
    # Load document and chunks
    documents = load_document()
    chunks = split_documents(documents)

    # Create BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    # Load FAISS vector database
    embeddings = get_embeddings()

    faiss_store = FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    faiss_retriever = faiss_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return bm25_retriever, faiss_retriever


if __name__ == "__main__":
    try:
        bm25, faiss = create_retrievers()

        query = "What are the major investment outcomes of the summit?"

        print("\nBM25 Search Results:")
        for doc in bm25.invoke(query):
            print(doc.page_content[:300])
            print("---")

        print("\nFAISS Search Results:")
        for doc in faiss.invoke(query):
            print(doc.page_content[:300])
            print("---")

    except Exception as error:
        print("Retrieval failed:", error)
