"""
Custom Exception Handling

Defines API-specific exceptions and global exception handlers for consistent error responses.
"""

import logging
from typing import Dict, Any, Optional

from fastapi import Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class APIException(Exception):
    """Base exception class for API errors"""
    
    def __init__(
        self,
        error_code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[Dict[str, Any]] = None,
        traceback: Optional[str] = None
    ):
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        self.traceback = traceback
        super().__init__(message)


class FileUploadException(APIException):
    """Exception raised during file upload operations"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FILE_UPLOAD_ERROR",
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details
        )


class FileValidationException(APIException):
    """Exception raised when file validation fails"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FILE_VALIDATION_ERROR",
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details
        )


class FileNotFoundException(APIException):
    """Exception raised when file is not found"""
    
    def __init__(self, file_id: str):
        super().__init__(
            error_code="FILE_NOT_FOUND",
            message=f"File '{file_id}' not found",
            status_code=status.HTTP_404_NOT_FOUND,
            details={"file_id": file_id}
        )


class ExtractionException(APIException):
    """Exception raised during document extraction"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="EXTRACTION_ERROR",
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details
        )


class ComparisonException(APIException):
    """Exception raised during document comparison"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="COMPARISON_ERROR",
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details
        )


class EmbeddingException(APIException):
    """Exception raised during embedding computation"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="EMBEDDING_ERROR",
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details
        )


class ValidationException(APIException):
    """Exception raised during request validation"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="VALIDATION_ERROR",
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details
        )


class TimeoutException(APIException):
    """Exception raised when operation times out"""
    
    def __init__(self, operation: str, timeout_seconds: int):
        super().__init__(
            error_code="OPERATION_TIMEOUT",
            message=f"Operation '{operation}' timed out after {timeout_seconds} seconds",
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            details={"operation": operation, "timeout_seconds": timeout_seconds}
        )


class ResourceNotFoundException(APIException):
    """Exception raised when a resource is not found"""
    
    def __init__(self, resource_type: str, resource_id: str):
        super().__init__(
            error_code="RESOURCE_NOT_FOUND",
            message=f"{resource_type} '{resource_id}' not found",
            status_code=status.HTTP_404_NOT_FOUND,
            details={"resource_type": resource_type, "resource_id": resource_id}
        )


async def handle_api_exception(request: Request, exc: APIException) -> JSONResponse:
    """Handle API exceptions and return consistent error response"""
    
    error_response = {
        "error": exc.error_code,
        "message": exc.message,
        "status_code": exc.status_code,
        "details": exc.details
    }
    
    # Only include traceback in debug mode
    if hasattr(request.app, "debug") and request.app.debug and exc.traceback:
        error_response["traceback"] = exc.traceback
    
    # Log the error
    logger.error(
        f"API Exception: {exc.error_code} - {exc.message}",
        extra={"status_code": exc.status_code, "details": exc.details}
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )


async def handle_general_exception(request: Request, exc: Exception) -> JSONResponse:
    """Handle unexpected exceptions"""
    
    error_code = "INTERNAL_SERVER_ERROR"
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    message = "An unexpected error occurred"
    
    # Log the error
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    
    error_response = {
        "error": error_code,
        "message": message,
        "status_code": status_code,
        "details": {}
    }
    
    # Include error details in debug mode
    if hasattr(request.app, "debug") and request.app.debug:
        import traceback
        error_response["traceback"] = traceback.format_exc()
    
    return JSONResponse(
        status_code=status_code,
        content=error_response
    )
