# Invest Telangana Global Summit 2026 – Hybrid RAG Assistant

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) application built to answer questions from the Invest Telangana Global Summit 2026 report.

It combines **BM25 keyword-based retrieval** and **FAISS vector-based retrieval** to find relevant information from the document. Google's Gemini model generates answers using the retrieved context.

The application provides an interactive chat interface using Streamlit.

## Technologies Used

- Python
- LangChain
- Google Gemini
- Gemini Embeddings
- FAISS
- BM25
- Streamlit
- Python-dotenv

## Project Architecture

1. **Document Ingestion:** Loads the summit report.
2. **Text Chunking:** Splits the document into smaller text chunks.
3. **Embeddings:** Converts text chunks into numerical vectors using Gemini embeddings.
4. **Vector Database:** Stores embeddings using FAISS.
5. **Keyword Retrieval:** Uses BM25 to retrieve relevant text.
6. **Hybrid Retrieval:** Combines BM25 and FAISS results.
7. **Answer Generation:** Uses Gemini to generate answers based on retrieved context.
8. **User Interface:** Streamlit provides an interactive question-and-answer interface.

## Project Structure

```text
Rag_Global Summit_2026/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── data/
│   └── Invest Telangana Global Summit 2026 Report.md
│
├── rag/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── hybrid_retrieval.py
│   └── generation.py
│
└── vectorstore/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mamidilavanya2229/invest-telangana-hybrid-rag.git
```

### 2. Navigate to the project folder

```bash
cd invest-telangana-hybrid-rag
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
EMBEDDING_MODEL=models/gemini-embedding-001
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace `your_google_api_key` with your own Google AI Studio API key.

**Never upload your `.env` file or API key to GitHub.**

### 7. Run the application

```bash
python -m streamlit run app.py
```

## Sample Questions

- What are the major investment outcomes of the summit?
- Which sectors received the highest investment commitments?
- How many employment opportunities are expected?
- How many investment MoUs were signed?
- What information is unavailable in the report?

## Key Features

- Document-based question answering
- Hybrid keyword and semantic retrieval
- Gemini-powered answer generation
- Interactive Streamlit chat interface
- Source document display
- Handling of questions with unavailable information


-## Application Screenshot

Here is a screenshot of the Hybrid RAG Assistant running in Streamlit:

![RAG Chatbot Screenshot](screenshots/rag-chatbot.png)

## GitHub Repository

https://github.com/mamidilavanya2229/invest-telangana-hybrid-rag

## Author

**Lavanya Mamidi**