
from langchain_classic.retrievers import EnsembleRetriever

from rag.retrieval import create_retrievers


def create_hybrid_retriever():
    bm25_retriever, faiss_retriever = create_retrievers()

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5],
        c=60
    )

    return hybrid_retriever


if __name__ == "__main__":
    try:
        retriever = create_hybrid_retriever()

        query = "What are the major investment outcomes of the summit?"

        results = retriever.invoke(query)

        print("\nHybrid Retrieval Results:")
        print("Total retrieved documents:", len(results))

        for index, doc in enumerate(results, start=1):
            print(f"\nResult {index}:")
            print(doc.page_content[:500])
            print("Metadata:", doc.metadata)
            print("-" * 50)

    except Exception as error:
        print("Hybrid retrieval failed:", error)
