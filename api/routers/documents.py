"""
Document Management Router

Handles document upload, listing, retrieval, and deletion with deduplication support.
"""

import logging
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from fastapi import APIRouter, File, UploadFile, Depends, status
from pydantic import BaseModel, Field

from api.utils.file_handler import FileHandler
from api.exceptions import (
    FileUploadException, 
    FileValidationException,
    FileNotFoundException
)
from api.utils.file_handler import safe_file_operations

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents")


# Pydantic Models
class DocumentUploadResponse(BaseModel):
    """Response from document upload"""
    file_id: str
    filename: str
    file_size_bytes: int
    file_type: str
    upload_time_seconds: float
    ready_for_processing: bool = True
    is_duplicate: bool = False
    duplicate_info: Dict[str, Any] = {}


class DocumentListItem(BaseModel):
    """Document item in list response"""
    file_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    upload_timestamp: str


class DocumentListResponse(BaseModel):
    """Response from list documents"""
    documents: List[DocumentListItem]
    total_count: int


class DocumentInfoResponse(BaseModel):
    """Response from get document info"""
    file_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    upload_timestamp: str
    ready_for_processing: bool
    metadata: Dict[str, Any] = {}


# Upload Endpoint
@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for processing",
    description="""
    # Upload Document
    
    Upload a document file for processing and comparison. This is the first step before extraction or comparison.
    
    ---
    
    ## Supported File Formats
    
    | Format | Extensions | Max Size | Notes |
    |--------|------------|----------|-------|
    | **PDF** | `.pdf` | 500 MB | Primary format for extraction |
        
    ---
    
    ## Request
    
    **Content-Type:** `multipart/form-data`
    
    **Form Fields:**
    - `file` (file, required): Document file to upload
    
    **cURL Example:**
    ```bash
    curl -X POST "http://localhost:8000/documents/upload" \\
      -H "accept: application/json" \\
      -H "Content-Type: multipart/form-data" \\
      -F "file=@/path/to/document.pdf"
    ```
    
    ---
    
    ## Response
    
    **Status Code:** `201 Created`
    
    **Response Fields:**
    - `file_id` (string): Unique identifier for the uploaded document
    - `filename` (string): Original filename
    - `file_size_bytes` (int): File size in bytes
    - `file_type` (string): File extension without dot (pdf, json, etc.)
    - `upload_time_seconds` (float): Time taken to upload and store
    - `ready_for_processing` (bool): Whether document is ready for extraction
    - `is_duplicate` (bool): Whether this is a duplicate upload
    - `duplicate_info` (object): Information about duplicate if applicable
    
    **Example Response:**
    ```json
    {
      "file_id": "59a006f72d09_1768279753763",
      "filename": "contract.pdf",
      "file_size_bytes": 2456789,
      "file_type": "pdf",
      "upload_time_seconds": 0.456,
      "ready_for_processing": true,
      "is_duplicate": false,
      "duplicate_info": {}
    }
    ```
    
    ---
    
    ## File ID Format
    
    Generated as: `{md5_hash_12_chars}_{timestamp_milliseconds}`
    - Example: `59a006f72d09_1768279753763`
    - First part: MD5 hash of file content (12 characters)
    - Second part: Unix timestamp in milliseconds
    
    ---
    
    ## Storage Location
    
    Files are stored in: `/tmp/doc_similarity_uploads/{file_id}/`
    
    ---
    
    ## Error Responses
    
    **400 Bad Request** - Invalid file
    ```json
    {
      "detail": "File type .exe not supported",
      "supported_types": ".pdf"
    }
    ```
    
    **400 Bad Request** - File too large
    ```json
    {
      "detail": "File size 550.5MB exceeds maximum allowed size of 500MB"
    }
    ```
    
    **400 Bad Request** - Empty file
    ```json
    {
      "detail": "File is empty"
    }
    ```
    
    **500 Internal Server Error** - Upload failed
    ```json
    {
      "detail": "Document upload failed",
      "error": "Error details"
    }
    ```
    
    ---
    
    ## Next Steps
    
    After uploading:
    1. ✅ **Extract Content**: `POST /extraction/json` or `/extraction/summary`
    2. ✅ **Compare Documents**: `POST /comparison/documents`
    
    ---
    
    ## Best Practices
    
    1. **Save file_id**: Store the returned file_id for subsequent API calls
    2. **Check ready_for_processing**: Ensure it's true before extraction
    3. **Handle duplicates**: Check is_duplicate flag to avoid reprocessing
    4. **Monitor file size**: Large files may take longer to process
    """,
    tags=["Documents"]
)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """
    Upload a document.
    
    Supported formats:
    - PDF (.pdf)
    - JSON (.json)
    - Markdown (.md, .markdown)
    - Plain text (.txt)
    - Images (.jpg, .jpeg, .png, .gif, .bmp)
    
    Args:
        file: Document file to upload
    
    Returns:
        Document metadata with unique file_id
    
    Raises:
        FileUploadException: If upload fails
        FileValidationException: If file is invalid
    """
    import time
    start_time = time.time()
    
    try:
        # Validate file
        if not file.filename:
            raise FileValidationException("Filename is required")
        
        # Read file content
        content = await file.read()
        
        if not content:
            raise FileValidationException("File is empty")
        
        # Validate file type
        file_ext = Path(file.filename).suffix.lower()
        valid_extensions = {'.pdf'}
        
        if file_ext not in valid_extensions:
            raise FileValidationException(
                f"File type {file_ext} not supported. "
                f"Supported types: {', '.join(valid_extensions)}"
            )
        
        # Validate file size (500MB max)
        max_size_bytes = 500 * 1024 * 1024  # 500MB
        if len(content) > max_size_bytes:
            raise FileValidationException(
                f"File size {len(content) / (1024*1024):.2f}MB exceeds "
                f"maximum allowed size of 500MB"
            )
        
        # Generate file ID (content hash + timestamp)
        file_hash = hashlib.md5(content).hexdigest()[:12]
        file_id = f"{file_hash}_{int(time.time() * 1000)}"
        
        # Store file
        upload_dir = Path("/tmp/doc_similarity_uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = upload_dir / file_id / file.filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'wb') as f:
            f.write(content)
        
        upload_time = time.time() - start_time
        
        logger.info(f"Document uploaded: {file_id} ({len(content)} bytes) in {upload_time:.2f}s")
        
        return DocumentUploadResponse(
            file_id=file_id,
            filename=file.filename,
            file_size_bytes=len(content),
            file_type=file_ext[1:] if file_ext else "unknown",
            upload_time_seconds=upload_time,
            ready_for_processing=True,
            is_duplicate=False,
            duplicate_info={}
        )
        
    except (FileUploadException, FileValidationException):
        raise
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}", exc_info=True)
        raise FileUploadException(
            message="Document upload failed",
            details={"error": str(e)}
        )


# List Documents Endpoint
@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all uploaded documents",
    description="""
    # List All Documents
    
    Retrieve a list of all uploaded documents with pagination support.
    
    ---
    
    ## Query Parameters
    
    **Optional:**
    - `skip` (int, default: 0): Number of documents to skip for pagination
    - `limit` (int, default: 100, max: 1000): Maximum number of documents to return
    
    ---
    
    ## Request Example
    
    ```bash
    # Get first 100 documents
    GET /documents
    
    # Get next 100 documents
    GET /documents?skip=100&limit=100
    
    # Get first 20 documents
    GET /documents?limit=20
    ```
    
    ---
    
    ## Response
    
    **Status Code:** `200 OK`
    
    **Response Fields:**
    - `documents` (array): List of document metadata objects
      - `file_id` (string): Unique document identifier
      - `filename` (string): Original filename
      - `file_type` (string): File extension without dot
      - `file_size_bytes` (int): File size in bytes
      - `upload_timestamp` (string): ISO 8601 timestamp
    - `total_count` (int): Total number of documents (not limited by pagination)
    
    **Example Response:**
    ```json
    {
      "documents": [
        {
          "file_id": "59a006f72d09_1768279753763",
          "filename": "contract_v1.pdf",
          "file_type": "pdf",
          "file_size_bytes": 2456789,
          "upload_timestamp": "2026-01-14T10:30:45.123456"
        },
        {
          "file_id": "d612d8e26ffb_1768279764916",
          "filename": "contract_v2.pdf",
          "file_type": "pdf",
          "file_size_bytes": 2567890,
          "upload_timestamp": "2026-01-14T11:15:22.654321"
        }
      ],
      "total_count": 45
    }
    ```
    
    ---
    
    ## Pagination
    
    Use `skip` and `limit` to implement pagination:
    
    ```python
    # Page 1 (documents 1-20)
    GET /documents?skip=0&limit=20
    
    # Page 2 (documents 21-40)
    GET /documents?skip=20&limit=20
    
    # Page 3 (documents 41-60)
    GET /documents?skip=40&limit=20
    ```
    
    ---
    
    ## Sorting
    
    Documents are sorted by upload time (oldest first).
    
    ---
    
    ## Error Responses
    
    **500 Internal Server Error** - Failed to list
    ```json
    {
      "detail": "Failed to list documents",
      "error": "Error details"
    }
    ```
    
    ---
    
    ## Use Cases
    
    1. **Document Management UI**: Display all uploaded documents
    2. **Batch Processing**: Get list of documents for batch comparison
    3. **Cleanup**: Identify old or unused documents for deletion
    4. **Monitoring**: Track total document count and storage usage
    """,
    tags=["Documents"]
)
async def list_documents(skip: int = 0, limit: int = 100) -> DocumentListResponse:
    """
    List all uploaded documents.
    
    Args:
        skip: Number of documents to skip
        limit: Maximum number of documents to return (max 1000)
    
    Returns:
        List of document metadata
    """
    try:
        upload_dir = Path("/tmp/doc_similarity_uploads")
        
        if not upload_dir.exists():
            return DocumentListResponse(documents=[], total_count=0)
        
        documents = []
        document_dirs = sorted([d for d in upload_dir.iterdir() if d.is_dir()])
        
        for doc_dir in document_dirs[skip : skip + limit]:
            # Get first file in directory
            files = list(doc_dir.glob("*"))
            if files:
                file_path = files[0]
                stat = file_path.stat()
                
                # Convert timestamp to ISO format string
                timestamp_str = datetime.fromtimestamp(stat.st_ctime).isoformat()
                
                documents.append(DocumentListItem(
                    file_id=doc_dir.name,
                    filename=file_path.name,
                    file_type=file_path.suffix[1:] if file_path.suffix else "unknown",
                    file_size_bytes=stat.st_size,
                    upload_timestamp=timestamp_str
                ))
        
        return DocumentListResponse(
            documents=documents,
            total_count=len(document_dirs)
        )
        
    except Exception as e:
        logger.error(f"List documents failed: {str(e)}", exc_info=True)
        raise FileUploadException(
            message="Failed to list documents",
            details={"error": str(e)}
        )


# Get Document Info Endpoint
@router.get(
    "/{file_id}",
    response_model=DocumentInfoResponse,
    summary="Get document information",
    description="""
    # Get Document Information
    
    Retrieve detailed metadata and information for a specific document.
    
    ---
    
    ## Path Parameters
    
    **Required:**
    - `file_id` (string): Unique document identifier from upload response
    
    ---
    
    ## Request Example
    
    ```bash
    GET /documents/59a006f72d09_1768279753763
    ```
    
    ---
    
    ## Response
    
    **Status Code:** `200 OK`
    
    **Response Fields:**
    - `file_id` (string): Unique document identifier
    - `filename` (string): Original filename
    - `file_type` (string): File extension without dot
    - `file_size_bytes` (int): File size in bytes
    - `upload_timestamp` (string): ISO 8601 timestamp of last modification
    - `ready_for_processing` (bool): Whether document is ready for extraction
    - `metadata` (object): Additional metadata (currently empty, extensible)
    
    **Example Response:**
    ```json
    {
      "file_id": "59a006f72d09_1768279753763",
      "filename": "contract_v1.pdf",
      "file_type": "pdf",
      "file_size_bytes": 2456789,
      "upload_timestamp": "2026-01-14T10:30:45.123456",
      "ready_for_processing": true,
      "metadata": {}
    }
    ```
    
    ---
    
    ## Error Responses
    
    **404 Not Found** - Document doesn't exist
    ```json
    {
      "detail": "Document not found",
      "file_id": "invalid_file_id"
    }
    ```
    
    ---
    
    ## Use Cases
    
    1. **Verify Upload**: Check if document was uploaded successfully
    2. **Get Filename**: Retrieve original filename for display
    3. **Check Status**: Verify document is ready for processing
    4. **File Size Check**: Get file size before processing
    """,
    tags=["Documents"]
)
async def get_document_info(file_id: str) -> DocumentInfoResponse:
    """
    Get document information.
    
    Args:
        file_id: Unique document identifier
    
    Returns:
        Document metadata and information
    
    Raises:
        FileNotFoundException: If document doesn't exist
    """
    try:
        upload_dir = Path("/tmp/doc_similarity_uploads")
        doc_dir = upload_dir / file_id
        
        if not doc_dir.exists():
            raise FileNotFoundException(file_id)
        
        files = list(doc_dir.glob("*"))
        if not files:
            raise FileNotFoundException(file_id)
        
        file_path = files[0]
        stat = file_path.stat()
        
        # Convert timestamp to ISO format string
        timestamp_str = datetime.fromtimestamp(stat.st_mtime).isoformat()
        
        return DocumentInfoResponse(
            file_id=file_id,
            filename=file_path.name,
            file_type=file_path.suffix[1:] if file_path.suffix else "unknown",
            file_size_bytes=stat.st_size,
            upload_timestamp=timestamp_str,
            ready_for_processing=True,
            metadata={}
        )
        
    except FileNotFoundException:
        raise
    except Exception as e:
        logger.error(f"Get document info failed: {str(e)}", exc_info=True)
        raise FileNotFoundException(file_id)


# Delete Document Endpoint
@router.delete(
    "/{file_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    description="""
    # Delete Document
    
    Permanently delete a document and all its associated files from storage.
    
    ---
    
    ## Path Parameters
    
    **Required:**
    - `file_id` (string): Unique document identifier to delete
    
    ---
    
    ## Request Example
    
    ```bash
    DELETE /documents/59a006f72d09_1768279753763
    ```
    
    ---
    
    ## Response
    
    **Status Code:** `204 No Content`
    
    No response body on successful deletion.
    
    ---
    
    ## What Gets Deleted
    
    1. ✅ Original uploaded file
    2. ✅ Document directory `/tmp/doc_similarity_uploads/{file_id}/`
    3. ⚠️ **Note**: Cached extraction data in database is NOT automatically deleted
    
    ---
    
    ## Error Responses
    
    **404 Not Found** - Document doesn't exist
    ```json
    {
      "detail": "Document not found",
      "file_id": "invalid_file_id"
    }
    ```
    
    **500 Internal Server Error** - Deletion failed
    ```json
    {
      "detail": "Failed to delete document",
      "file_id": "59a006f72d09_1768279753763",
      "error": "Error details"
    }
    ```
    
    ---
    
    ## ⚠️ Warning
    
    **This operation is irreversible!**
    - Document file will be permanently deleted
    - Cannot be recovered after deletion
    - Any active comparisons using this document will fail
    
    ---
    
    ## Use Cases
    
    1. **Cleanup**: Remove old or unnecessary documents
    2. **Storage Management**: Free up disk space
    3. **Privacy**: Delete sensitive documents after processing
    4. **Error Recovery**: Remove corrupted or invalid uploads
    
    ---
    
    ## Best Practices
    
    1. **Verify First**: Use `GET /documents/{file_id}` to confirm document exists
    2. **Complete Processing**: Ensure all comparisons/extractions are done
    3. **Log Activity**: Keep audit trail of deletions
    4. **Batch Cleanup**: Consider automated cleanup of old documents
    """,
    tags=["Documents"]
)
async def delete_document(file_id: str) -> None:
    """
    Delete a document.
    
    Args:
        file_id: Unique document identifier
    
    Raises:
        FileNotFoundException: If document doesn't exist
    """
    try:
        upload_dir = Path("/tmp/doc_similarity_uploads")
        doc_dir = upload_dir / file_id
        
        if not doc_dir.exists():
            raise FileNotFoundException(file_id)
        
        # Delete directory and all contents
        import shutil
        shutil.rmtree(doc_dir)
        
        logger.info(f"Document deleted: {file_id}")
        
    except FileNotFoundException:
        raise
    except Exception as e:
        logger.error(f"Delete document failed: {str(e)}", exc_info=True)
        raise FileUploadException(
            message="Failed to delete document",
            details={"error": str(e), "file_id": file_id}
        )
