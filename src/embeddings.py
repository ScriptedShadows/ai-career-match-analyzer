"""
embeddings.py
-------------
Handles text chunking, embedding generation (OpenAI), and ChromaDB storage.
Implements the retrieval side of the RAG pipeline.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 5
COLLECTION_RESUME = "resume_chunks"
COLLECTION_JD = "jd_chunks"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class EmbeddingStore:
    """
    Manages chunking, embedding, and semantic retrieval for resume + JD text.

    Each analysis session uses a unique session_id to namespace collections,
    so concurrent users don't interfere with each other.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small",
        session_id: Optional[str] = None,
    ) -> None:
        """
        Initialize the EmbeddingStore.

        Args:
            persist_dir: Directory for ChromaDB persistence. Defaults to env var or ./chroma_db.
            embedding_model: OpenAI embedding model to use.
            session_id: Unique ID for this session. Auto-generated if not provided.
        """
        self.persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self._client = self._init_chroma_client()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        logger.info("EmbeddingStore initialized (session=%s)", self.session_id)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_resume(self, text: str) -> int:
        """
        Chunk and embed resume text, storing in ChromaDB.

        Args:
            text: Full resume text.

        Returns:
            Number of chunks stored.
        """
        return self._ingest(text, self._resume_collection_name())

    def ingest_job_description(self, text: str) -> int:
        """
        Chunk and embed job description text, storing in ChromaDB.

        Args:
            text: Full job description text.

        Returns:
            Number of chunks stored.
        """
        return self._ingest(text, self._jd_collection_name())

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_relevant_resume_chunks(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[str]:
        """
        Retrieve resume chunks most semantically similar to the query.

        Args:
            query: The search query (typically a job requirement or skill).
            top_k: Number of top results to return.

        Returns:
            List of relevant text chunks.
        """
        return self._query_collection(self._resume_collection_name(), query, top_k)

    def get_relevant_jd_chunks(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[str]:
        """
        Retrieve JD chunks most semantically similar to the query.

        Args:
            query: The search query (typically a resume skill or experience).
            top_k: Number of top results to return.

        Returns:
            List of relevant text chunks.
        """
        return self._query_collection(self._jd_collection_name(), query, top_k)

    def get_full_resume_context(self, n_chunks: int = 20) -> str:
        """Return a broad sample of resume chunks for holistic analysis."""
        return self._get_all_chunks(self._resume_collection_name(), n_chunks)

    def get_full_jd_context(self, n_chunks: int = 20) -> str:
        """Return a broad sample of JD chunks for holistic analysis."""
        return self._get_all_chunks(self._jd_collection_name(), n_chunks)

    def cleanup_session(self) -> None:
        """Delete all ChromaDB collections for this session (cleanup after use)."""
        for name in [self._resume_collection_name(), self._jd_collection_name()]:
            try:
                self._client.delete_collection(name)
                logger.debug("Deleted collection: %s", name)
            except Exception as exc:
                logger.debug("Could not delete collection %s: %s", name, exc)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_chroma_client(self) -> chromadb.Client:
        os.makedirs(self.persist_dir, exist_ok=True)
        return chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    def _ingest(self, text: str, collection_name: str) -> int:
        """Generic ingest: chunk → embed → store."""
        chunks = self._splitter.split_text(text)
        if not chunks:
            raise ValueError("No text chunks generated — input text may be empty.")

        collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Embed in batches of 100 to stay within API limits
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors = self.embeddings.embed_documents(batch)
            ids = [f"{collection_name}_{i + j}" for j in range(len(batch))]
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=batch,
            )

        logger.info("Ingested %d chunks into '%s'", len(chunks), collection_name)
        return len(chunks)

    def _query_collection(self, collection_name: str, query: str, top_k: int) -> list[str]:
        """Perform similarity search against a collection."""
        try:
            collection = self._client.get_collection(collection_name)
        except Exception:
            logger.warning("Collection '%s' not found — returning empty results", collection_name)
            return []

        query_vector = self.embeddings.embed_query(query)
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, collection.count()),
        )
        docs: list[str] = results.get("documents", [[]])[0]
        return docs

    def _get_all_chunks(self, collection_name: str, n: int) -> str:
        """Retrieve up to n chunks from a collection and join them."""
        try:
            collection = self._client.get_collection(collection_name)
            results = collection.get(limit=n)
            docs = results.get("documents", [])
            return "\n\n".join(docs)
        except Exception as exc:
            logger.warning("Could not fetch chunks from '%s': %s", collection_name, exc)
            return ""

    def _resume_collection_name(self) -> str:
        return f"{COLLECTION_RESUME}_{self.session_id}"

    def _jd_collection_name(self) -> str:
        return f"{COLLECTION_JD}_{self.session_id}"
