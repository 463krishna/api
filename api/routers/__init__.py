"""
API Routers Package

Contains all API endpoint routers for documents, extraction, comparison, and embeddings.
"""

from api.routers import documents, extraction, comparison, embedding

__all__ = ["documents", "extraction", "comparison", "embedding"]
