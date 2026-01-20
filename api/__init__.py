"""
FastAPI Application Package
Integrates with doc_similarity library for document comparison and analysis
"""

__version__ = "1.0.0"
__title__ = "Document Similarity API"
__description__ = "RESTful API for document extraction, comparison, and embedding-based similarity analysis"
__author__ = "Dev Team"

from api.main import app

__all__ = ["app"]
