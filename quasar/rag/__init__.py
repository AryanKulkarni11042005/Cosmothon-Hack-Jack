"""FAISS RAG chunker, index builder, retriever, and recall@5 evaluator."""
from .retriever import Retriever, retrieve

__all__ = ["Retriever", "retrieve"]
