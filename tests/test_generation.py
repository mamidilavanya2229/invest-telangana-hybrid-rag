
import pytest
from unittest.mock import patch, MagicMock

from rag.generation import generate_answer


def test_empty_question():
    with pytest.raises(ValueError, match="valid question"):
        generate_answer("")


def test_invalid_question():
    with pytest.raises(ValueError, match="valid question"):
        generate_answer(None)


@patch("rag.generation.os.getenv")
def test_missing_api_key(mock_getenv):
    mock_getenv.side_effect = lambda key, default=None: (
        None if key == "GOOGLE_API_KEY" else default
    )

    with pytest.raises(ValueError, match="GOOGLE_API_KEY is missing"):
        generate_answer("What are the investment outcomes?")


@patch("rag.generation.create_hybrid_retriever")
def test_retrieval_failure(mock_retriever):
    mock_retriever.side_effect = Exception("Retrieval failed")

    with patch("rag.generation.os.getenv", return_value="fake-api-key"):
        with pytest.raises(RuntimeError, match="Unable to retrieve documents"):
            generate_answer("What are the investment outcomes?")


@patch("rag.generation.ChatGoogleGenerativeAI")
@patch("rag.generation.create_hybrid_retriever")
def test_successful_answer(mock_retriever, mock_gemini):
    fake_doc = MagicMock()
    fake_doc.page_content = "The summit received investment commitments."
    fake_doc.metadata = {"source": "summit_report.md"}

    mock_retriever.return_value.invoke.return_value = [fake_doc]

    mock_gemini.return_value.invoke.return_value.text = (
        "The summit received investment commitments."
    )

    with patch("rag.generation.os.getenv") as mock_getenv:
        mock_getenv.side_effect = lambda key, default=None: {
            "GOOGLE_API_KEY": "fake-api-key",
            "GEMINI_MODEL": default
        }.get(key)

        answer, sources = generate_answer("What are the investment outcomes?")

    assert "investment commitments" in answer
    assert sources == ["summit_report.md"]
