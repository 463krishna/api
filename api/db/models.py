# Database Models for Document Processing
from sqlalchemy import Column, String, Text, DateTime, Integer, Float, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()


class DocumentMetadata(Base):
	"""
	Store document metadata and extraction status.
	
	Tracks document information, extraction progress, and error handling.
	"""
	__tablename__ = "document_metadata"
	
	file_id = Column(String, primary_key=True, index=True)
	filename = Column(String, nullable=False)
	file_size_bytes = Column(Integer, nullable=True)
	upload_timestamp = Column(DateTime, default=datetime.utcnow)
	
	# Extraction status tracking
	extraction_status = Column(String, default="pending")  # pending, processing, completed, failed
	extraction_timestamp = Column(DateTime, nullable=True)
	extraction_duration_seconds = Column(Float, nullable=True)
	error_message = Column(Text, nullable=True)
	
	# Extraction settings used
	ocr_applied = Column(Boolean, default=False)
	extraction_config = Column(Text, nullable=True)  # JSON string of config used


class ExtractedJSON(Base):
	"""
	Store extracted document structure as unified JSON.
	
	Contains the complete hierarchical document structure with:
	- Pages with content and metadata
	- Sections/headings hierarchy
	- Tables with headers and rows
	- Images and figures
	"""
	__tablename__ = "extracted_json"
	
	file_id = Column(String, primary_key=True, index=True)
	json_data = Column(Text, nullable=False)  # Complete hierarchical document structure (JSON string)
	extraction_timestamp = Column(DateTime, default=datetime.utcnow)
