"""
API Configuration and Logging Setup

Manages application settings, environment variables, and structured logging configuration.
"""

import logging
import logging.handlers
import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings from environment variables"""
    
    # Application
    app_title: str = "Document Similarity API"
    app_description: str = "RESTful API for document extraction, comparison, and similarity analysis"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")
    
    # Server
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    workers: int = Field(default=4, env="WORKERS")
    
    # File Upload
    upload_dir: str = Field(default="/tmp/doc_similarity_uploads", env="UPLOAD_DIR")
    max_upload_size_mb: int = Field(default=500, env="MAX_UPLOAD_SIZE_MB")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    logs_dir: str = Field(default="logs", env="LOGS_DIR")
    
    # CORS
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080", "http://localhost:5173"],
        env="CORS_ORIGINS"
    )
    
    # Processing
    embedding_model: str = Field(default="BAAI/bge-m3", env="EMBEDDING_MODEL")
    extraction_timeout_seconds: int = Field(default=300, env="EXTRACTION_TIMEOUT_SECONDS")
    comparison_timeout_seconds: int = Field(default=300, env="COMPARISON_TIMEOUT_SECONDS")
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    def __post_init__(self):
        """Post-initialization setup"""
        # Create upload directory if it doesn't exist
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        
        # Create logs directory if it doesn't exist
        Path(self.logs_dir).mkdir(parents=True, exist_ok=True)
        
        # Parse CORS origins if string is passed
        if isinstance(self.cors_origins, str):
            self.cors_origins = [origin.strip() for origin in self.cors_origins.split(",")]


def setup_logging(log_level: str = "INFO", logs_dir: str = "logs") -> None:
    """
    Configure structured logging with file and console handlers.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        logs_dir: Directory for log files
    """
    # Create logs directory
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    simple_formatter = logging.Formatter(
        fmt="%(levelname)s - %(message)s"
    )
    
    # Console handler (colored output if available)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    console_handler.setFormatter(simple_formatter)
    
    try:
        # Try to add colors if available
        import colorlog
        console_handler = colorlog.StreamHandler()
        console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        console_handler.setFormatter(colorlog.ColoredFormatter(
            "%(log_color)s%(levelname)-8s%(reset)s %(blue)s%(message)s",
            log_colors={
                'DEBUG': 'cyan',
                'INFO': 'green',
                'WARNING': 'yellow',
                'ERROR': 'red',
                'CRITICAL': 'red,bg_white',
            }
        ))
    except ImportError:
        pass
    
    root_logger.addHandler(console_handler)
    
    # File handler (rotating)
    log_file = Path(logs_dir) / "app.log"
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10485760,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)
    
    # Error file handler
    error_file = Path(logs_dir) / "errors.log"
    error_handler = logging.handlers.RotatingFileHandler(
        error_file,
        maxBytes=10485760,  # 10MB
        backupCount=5
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(error_handler)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized - Level: {log_level}, Directory: {logs_dir}")
