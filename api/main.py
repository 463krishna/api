"""
FastAPI Application Main Entry Point

Creates and configures the FastAPI application with all routers, middleware,
and exception handlers for document similarity processing.

Endpoints:
- /api/v1/documents - Document management (upload, list, delete)
- /api/v1/extraction - Document extraction (pages, sections, tables, search)
- /api/v1/comparison - Document comparison
- /api/v1/embedding - Text embeddings and similarity
- /health - Health check endpoint
"""

import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from api.config import Settings, setup_logging
from api.exceptions import APIException, handle_api_exception, handle_general_exception
from api.routers import documents, extraction, comparison, embedding
from api.db import init_db


# Initialize settings
settings = Settings()
setup_logging(settings.log_level, settings.logs_dir)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager"""
    # Startup
    logger.info(f"Starting {settings.app_title} v{settings.app_version}")
    logger.info(f"Environment: {settings.environment}")
    logger.info(f"Debug mode: {settings.debug}")
    
    # Initialize database
    try:
        init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    yield
    # Shutdown
    logger.info("Shutting down application")


# Create FastAPI application
app = FastAPI(
    title=settings.app_title,
    description=settings.app_description,
    version=settings.app_version,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add exception handlers
app.add_exception_handler(APIException, handle_api_exception)
app.add_exception_handler(Exception, handle_general_exception)

# Include routers (tags are defined in endpoint decorators)
app.include_router(documents.router, prefix="/api/v1")
app.include_router(extraction.router, prefix="/api/v1")
app.include_router(comparison.router, prefix="/api/v1")
app.include_router(embedding.router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
async def health_check() -> Dict[str, Any]:
    """
    Health check endpoint
    
    Returns:
        dict: Health status and basic info
    """
    return {
        "status": "ok",
        "service": settings.app_title,
        "version": settings.app_version,
        "environment": settings.environment
    }


@app.get("/", tags=["Info"])
async def api_info() -> Dict[str, Any]:
    """
    API information endpoint
    
    Returns:
        dict: API metadata and documentation links
    """
    return {
        "title": settings.app_title,
        "description": settings.app_description,
        "version": settings.app_version,
        "documentation": {
            "swagger": "/api/docs",
            "redoc": "/api/redoc",
            "openapi": "/api/openapi.json"
        },
        "endpoints": {
            "documents": "/api/v1/documents",
            "extraction": "/api/v1/extraction",
            "comparison": "/api/v1/comparison",
            "embedding": "/api/v1/embedding"
        },
        "health": "/health"
    }


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware to log all HTTP requests and responses"""
    import time
    from uuid import uuid4
    
    request_id = str(uuid4())
    request.state.request_id = request_id
    
    logger.info(f"[{request_id}] {request.method} {request.url.path}")
    
    start_time = time.time()
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        logger.info(
            f"[{request_id}] Completed with status {response.status_code} "
            f"(took {process_time:.2f}s)"
        )
        response.headers["X-Process-Time"] = str(process_time)
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as exc:
        process_time = time.time() - start_time
        logger.error(
            f"[{request_id}] Error processing request (took {process_time:.2f}s)",
            exc_info=True
        )
        raise


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=1 if settings.debug else settings.workers,
        log_level=settings.log_level.lower()
    )
