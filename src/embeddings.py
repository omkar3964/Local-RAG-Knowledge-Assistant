
"""
File: embeddings.py

Description
-----------
Gemini embedding model setup.

Text chunks are converted into numeric vectors so we can
search by meaning instead of exact keywords.

Text Chunk -> Embedding Model -> Vector
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def get_embedding_model(model_name: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """
    Create a Gemini embedding client using the API key from .env.

    Args:
        model_name: Optional Gemini embedding model name.

    Returns:
        GoogleGenerativeAIEmbeddings: Initialized embedding model.

    Raises:
        ValueError: If Gemini API key is missing.
        RuntimeError: If embedding client initialization fails.
    """

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

    selected_model = (model_name or os.getenv("EMBEDDING_MODEL")or DEFAULT_EMBEDDING_MODEL)

    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=selected_model,
            google_api_key=gemini_api_key,
        )

    except Exception as exc:
        raise RuntimeError(
            "Failed to initialize Gemini embedding client. "
            "Check GEMINI_API_KEY and EMBEDDING_MODEL."
        ) from exc

    return embeddings


def get_embedding_model_name() -> str:
    """
    Return the currently configured embedding model name.
    """

    return (os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL)
