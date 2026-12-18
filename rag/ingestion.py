
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = BASE_DIR / "data" / "Invest Telangana Global Summit 2026 Report.md"


def load_document():
    if not FILE_PATH.exists():
        raise FileNotFoundError(f"Document not found: {FILE_PATH}")

    loader = TextLoader(str(FILE_PATH), encoding="utf-8")
    documents = loader.load()

    if not documents:
        raise ValueError("No readable content in the document")

    print("Document loaded successfully!")
    print("Total documents:", len(documents))

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created")

    print("Chunking completed successfully!")
    print("Total chunks:", len(chunks))

    return chunks


if __name__ == "__main__":
    try:
        documents = load_document()
        chunks = split_documents(documents)

        print("\nFirst chunk preview:")
        print(chunks[0].page_content[:500])

        print("\nMetadata:")
        print(chunks[0].metadata)

    except Exception as error:
        print("Ingestion failed:", error)
