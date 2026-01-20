"""
File Handling Utilities

Handles file validation, storage, and retrieval operations.
"""

import logging
import hashlib
from pathlib import Path
from typing import Optional, Set, Tuple
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class FileHandler:
    """Utility class for file operations"""
    
    # Supported file extensions and MIME types
    SUPPORTED_EXTENSIONS = {
        '.pdf', '.json', '.md', '.markdown', '.txt',
        '.jpg', '.jpeg', '.png', '.gif', '.bmp'
    }
    
    MIME_TYPES = {
        'pdf': 'application/pdf',
        'json': 'application/json',
        'md': 'text/markdown',
        'markdown': 'text/markdown',
        'txt': 'text/plain',
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
        'gif': 'image/gif',
        'bmp': 'image/bmp'
    }
    
    MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500MB
    
    @staticmethod
    def validate_extension(filename: str) -> bool:
        """Validate file extension"""
        ext = Path(filename).suffix.lower()
        return ext in FileHandler.SUPPORTED_EXTENSIONS
    
    @staticmethod
    def validate_file_size(size_bytes: int) -> bool:
        """Validate file size"""
        return size_bytes <= FileHandler.MAX_FILE_SIZE_BYTES
    
    @staticmethod
    def get_file_type(filename: str) -> str:
        """Get file type from filename"""
        ext = Path(filename).suffix.lower().lstrip('.')
        return ext or 'unknown'
    
    @staticmethod
    def generate_file_id(filename: str, content: bytes) -> str:
        """Generate unique file ID"""
        content_hash = hashlib.md5(content).hexdigest()[:12]
        return f"{content_hash}_{int(__import__('time').time() * 1000)}"
    
    @staticmethod
    def get_file_path(file_id: str) -> Optional[Path]:
        """Get file path for a file ID"""
        upload_dir = Path("/tmp/doc_similarity_uploads")
        doc_dir = upload_dir / file_id
        
        if doc_dir.exists():
            files = list(doc_dir.glob("*"))
            if files:
                return files[0]
        
        return None
    
    @staticmethod
    def save_file(file_id: str, filename: str, content: bytes) -> Path:
        """Save file to disk"""
        upload_dir = Path("/tmp/doc_similarity_uploads")
        doc_dir = upload_dir / file_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = doc_dir / filename
        file_path.write_bytes(content)
        
        logger.info(f"File saved: {file_path} ({len(content)} bytes)")
        return file_path
    
    @staticmethod
    def delete_file(file_id: str) -> bool:
        """Delete file and directory"""
        import shutil
        upload_dir = Path("/tmp/doc_similarity_uploads")
        doc_dir = upload_dir / file_id
        
        if doc_dir.exists():
            shutil.rmtree(doc_dir)
            logger.info(f"File deleted: {doc_dir}")
            return True
        
        return False


@contextmanager
def safe_file_operations(file_id: str):
    """Context manager for safe file operations"""
    try:
        file_path = FileHandler.get_file_path(file_id)
        if file_path:
            yield file_path
        else:
            raise FileNotFoundError(f"File not found: {file_id}")
    except Exception as e:
        logger.error(f"Error in file operation: {str(e)}")
        raise
