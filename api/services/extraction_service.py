"""
Document Extraction Service Layer

Provides high-level extraction, caching, and JSON processing capabilities.
Orchestrates the UltraDoclingPipeline and manages database operations.

Responsibilities:
- Extract PDFs and convert to unified JSON format
- Cache extracted JSON in database
- Retrieve cached documents
- Process cached JSON for specific endpoints
- Manage extraction status and metadata
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from sqlalchemy.orm import Session

from api.db.models import DocumentMetadata, ExtractedJSON
from api.exceptions import ExtractionException, FileNotFoundException
from doc_similarity.sota_extractor import SOTADocumentExtractor

logger = logging.getLogger(__name__)


class ExtractionService:
	"""
	Service for managing document extraction, caching, and structured data access.
	
	Responsibilities:
	- Extract PDFs and convert to unified JSON format
	- Cache extracted JSON in database
	- Retrieve cached documents
	- Process cached JSON for specific endpoints
	- Manage extraction status and metadata
	"""
	
	def __init__(self, db_session: Session):
		"""Initialize extraction service with database session."""
		self.session = db_session
	
	def get_or_extract_json(
		self,
		file_id: str,
		force_reextract: bool = False
	) -> Tuple[Dict[str, Any], bool]:
		"""
		Get cached JSON or extract if not available.
		
		Args:
			file_id: Unique document identifier
			force_reextract: If True, bypass cache and re-extract
		
		Returns:
			Tuple of (extracted_json_dict, is_cached)
			where is_cached is True if data was retrieved from cache
		
		Raises:
			ExtractionException: If extraction fails
			FileNotFoundException: If PDF file not found
		"""
		# Check if cached and not forced to re-extract
		if not force_reextract:
			cached_json = self._get_cached_json(file_id)
			if cached_json:
				logger.info(f"Using cached JSON for file_id={file_id}")
				return cached_json, True
		
		# Construct pdf_path from file_id
		upload_dir = Path("/tmp/doc_similarity_uploads")
		file_dir = upload_dir / file_id
		
		# Find the PDF file in the directory
		pdf_file = None
		if file_dir.exists():
			for file in file_dir.glob("*.pdf"):
				pdf_file = file
				break
		
		if not pdf_file or not pdf_file.exists():
			raise FileNotFoundException(f"PDF file not found for file_id={file_id}")
		
		# Extract new
		logger.info(f"Extracting JSON for file_id={file_id}, pdf_path={pdf_file}")
		extracted_json = self._extract_and_cache(
			file_id=file_id,
			pdf_path=str(pdf_file),
			filename=pdf_file.name
		)
		
		return extracted_json, False
	
	def _get_cached_json(self, file_id: str) -> Optional[Dict[str, Any]]:
		"""
		Retrieve cached JSON from database.
		
		Args:
			file_id: Document identifier
		
		Returns:
			Parsed JSON dict or None if not found
		"""
		try:
			extracted = self.session.query(ExtractedJSON).filter_by(file_id=file_id).first()
			if extracted:
				return json.loads(extracted.json_data)
			return None
		except Exception as e:
			logger.error(f"Failed to retrieve cached JSON for {file_id}: {e}")
			return None
	
	def _extract_and_cache(
		self,
		file_id: str,
		pdf_path: str,
		filename: Optional[str]
	) -> Dict[str, Any]:
		"""
		Extract PDF and cache the result using SOTADocumentExtractor.
		
		Args:
			file_id: Document identifier
			pdf_path: Path to PDF
			filename: Original filename
		
		Returns:
			Extracted JSON structure
		
		Raises:
			ExtractionException: If extraction fails
		"""
		start_time = time.time()
		
		try:
			# Update extraction status
			self._update_extraction_status(file_id, "processing", filename)
			
			# Validate PDF exists
			pdf_file = Path(pdf_path)
			if not pdf_file.exists():
				raise FileNotFoundException(str(pdf_path))
			
			# Initialize SOTA extractor
			logger.info(f"Running SOTA extraction for {pdf_path}")
			extractor = SOTADocumentExtractor(pdf_path=pdf_path)
			
			# Extract pages to get document structure
			pages_result = extractor.extract_pages()
			if pages_result.is_err():
				raise ExtractionException(
					message="Failed to extract pages",
					details={"error": str(pages_result.error)}
				)
			pages = pages_result.value
			
			# Extract sections
			sections_result = extractor.extract_sections()
			sections = sections_result.value if sections_result.is_ok() else []
			
			# Extract tables
			tables_result = extractor.extract_all_tables()
			tables = tables_result.value if tables_result.is_ok() else []
			
			# Get metadata
			metadata = extractor._extract_metadata()
			
			# Build unified JSON format
			json_structure = self._build_unified_json(
				file_id=file_id,
				filename=filename,
				pages=pages,
				sections=sections,
				tables=tables,
				metadata=metadata
			)
			
			# Cache in database
			duration_seconds = time.time() - start_time
			self._store_extracted_json(
				file_id=file_id,
				json_structure=json_structure,
				duration_seconds=duration_seconds
			)
			
			# Update status
			self._update_extraction_status(
				file_id,
				"completed",
				filename,
				duration_seconds
			)
			
			logger.info(f"Extraction completed for {file_id} in {duration_seconds:.2f}s")
			return json_structure
			
		except FileNotFoundException:
			self._update_extraction_status(file_id, "failed", filename, error="PDF file not found")
			raise
		except Exception as e:
			logger.error(f"Extraction failed for {file_id}: {str(e)}", exc_info=True)
			self._update_extraction_status(file_id, "failed", filename, error=str(e))
			raise ExtractionException(
				message="Failed to extract PDF",
				details={
					"file_id": file_id,
					"pdf_path": pdf_path,
					"error": str(e)
				}
			)
	
	def _build_unified_json(
		self,
		file_id: str,
		filename: Optional[str],
		pages: List[Any],
		sections: List[Any],
		tables: List[Any],
		metadata: Any
	) -> Dict[str, Any]:
		"""
		Build unified JSON format from SOTA extractor results.
		
		Args:
			file_id: Document identifier
			filename: Original filename
			pages: List of PageData from SOTADocumentExtractor
			sections: List of Section from SOTADocumentExtractor
			tables: List of TableData from SOTADocumentExtractor
			metadata: DocumentMetadata from SOTADocumentExtractor
		
		Returns:
			Unified JSON structure
		"""
		try:
			# Convert pages to JSON serializable format using to_dict()
			pages_json = []
			for page in pages:
				# Use the PageData.to_dict() method for complete serialization
				if hasattr(page, 'to_dict'):
					pages_json.append(page.to_dict())
				else:
					# Fallback for compatibility
					page_data = {
						"page_num": page.metadata.page_number,
						"width": page.metadata.dimensions.width,
						"height": page.metadata.dimensions.height,
						"text": page.text,
						"text_blocks": len(page.text_blocks),
						"images": len(page.images),
						"char_count": page.metadata.char_count,
						"word_count": page.metadata.word_count
					}
					pages_json.append(page_data)
			
			# Convert sections to JSON serializable format using to_dict()
			# NOTE: sections is a SINGLE Section root object, not a list
			sections_json = {}
			total_sections_count = 0
			if sections:
				# Use the Section.to_dict() method for complete serialization
				if hasattr(sections, 'to_dict'):
					sections_json = sections.to_dict(include_children=True)
					
					# Count total sections recursively
					def count_sections(section_dict):
						count = 1
						if 'children' in section_dict and section_dict['children']:
							for child in section_dict['children']:
								count += count_sections(child)
						return count
					
					total_sections_count = count_sections(sections_json)
				else:
					# Fallback for compatibility
					def flatten_sections(section, depth=0):
						nonlocal total_sections_count
						total_sections_count += 1
						section_dict = {
							"heading": section.heading,
							"level": section.level,
							"text_preview": section.text_content[:200] if section.text_content else "",
							"children": []
						}
						if hasattr(section, 'children') and section.children:
							for child in section.children:
								section_dict["children"].append(flatten_sections(child, depth + 1))
						return section_dict
					
					sections_json = flatten_sections(sections)
			
			# Convert tables to JSON serializable format using to_dict()
			tables_json = []
			for table in tables:
				# Use the TableData.to_dict() method for complete cell data
				if hasattr(table, 'to_dict'):
					tables_json.append(table.to_dict())
				else:
					# Fallback for compatibility
					table_data = {
						"row_count": getattr(table, 'row_count', 0),
						"col_count": getattr(table, 'col_count', 0),
						"table_id": getattr(table, 'table_id', ''),
						"page_number": getattr(table, 'page_number', 1),
						"caption": getattr(table, 'caption', ''),
						"cells": []
					}
					tables_json.append(table_data)
			
			# Construct unified JSON
			unified_json = {
				"document_id": file_id,
				"document_name": filename or metadata.title or "unknown",
				"metadata": {
					"title": metadata.title,
					"author": metadata.author,
					"total_pages": len(pages),
					"file_size_bytes": metadata.file_size_bytes,
					"extraction_timestamp": datetime.utcnow().isoformat() + "Z",
					"extractor": "SOTADocumentExtractor",
					"ocr_applied": False
				},
				"pages": pages_json,
				"sections_index": sections_json,
				"tables_index": tables_json,
				"content_summary": {
					"total_pages": len(pages),
					"total_sections": total_sections_count,
					"total_tables": len(tables),
					"total_images": sum(len(page.images) for page in pages)
				}
			}
			
			return unified_json
			
		except Exception as e:
			logger.error(f"Failed to build unified JSON: {e}", exc_info=True)
			raise ExtractionException(
				message="Failed to build unified JSON",
				details={"error": str(e)}
			)
	
	def _convert_to_unified_json(
		self,
		doc: Any,
		file_id: str,
		filename: Optional[str] = None
	) -> Dict[str, Any]:
		"""
		Convert docling ConversionResult to unified JSON format.
		
		Args:
			doc: ConversionResult from docling pipeline
			file_id: Document identifier
			filename: Original filename
		
		Returns:
			Structured JSON with unified format
		"""
		try:
			# Extract document structure from docling result
			pages = []
			sections_index = []
			tables_index = []
			
			# If doc has document attribute, use it
			if hasattr(doc, 'document'):
				docling_doc = doc.document
			else:
				docling_doc = doc
			
			# Count items
			total_pages = len(docling_doc.pages) if hasattr(docling_doc, 'pages') else 0
			total_sections = self._count_items(docling_doc, 'section')
			total_tables = self._count_items(docling_doc, 'table')
			total_images = self._count_items(docling_doc, 'picture')
			
			# Extract pages
			if hasattr(docling_doc, 'pages'):
				for idx, page in enumerate(docling_doc.pages, 1):
					page_data = self._extract_page_data(page, idx)
					pages.append(page_data)
			
			# Build sections index
			if hasattr(docling_doc, 'heading_hierarchy'):
				sections_index = self._build_sections_index(docling_doc)
			
			# Build tables index
			if hasattr(docling_doc, 'tables'):
				tables_index = self._build_tables_index(docling_doc)
			
			# Construct unified JSON
			unified_json = {
				"document_id": file_id,
				"document_name": filename or "unknown",
				"metadata": {
					"total_pages": total_pages,
					"extraction_timestamp": datetime.utcnow().isoformat() + "Z",
					"docling_version": "1.0.0",
					"ocr_applied": False
				},
				"pages": pages,
				"sections_index": sections_index,
				"tables_index": tables_index,
				"content_summary": {
					"total_sections": total_sections,
					"total_tables": total_tables,
					"total_images": total_images
				}
			}
			
			return unified_json
			
		except Exception as e:
			logger.error(f"Failed to convert document to unified JSON: {e}", exc_info=True)
			raise ExtractionException(
				message="Failed to convert extracted data to JSON",
				details={"error": str(e)}
			)
	
	def _extract_page_data(self, page: Any, page_num: int) -> Dict[str, Any]:
		"""Extract page content and metadata."""
		return {
			"page_num": page_num,
			"width": getattr(page, 'width', 612),
			"height": getattr(page, 'height', 792),
			"content": self._extract_page_text(page),
			"sections": self._extract_page_sections(page),
			"tables": self._extract_page_tables(page),
			"images": self._extract_page_images(page)
		}
	
	def _extract_page_text(self, page: Any) -> str:
		"""Extract all text from page."""
		text_parts = []
		if hasattr(page, 'text'):
			text_parts.append(page.text)
		elif hasattr(page, 'children'):
			for item in page.children:
				if hasattr(item, 'text'):
					text_parts.append(item.text)
		return "\n".join(text_parts)
	
	def _extract_page_sections(self, page: Any) -> List[Dict[str, Any]]:
		"""Extract sections from page."""
		sections = []
		section_id = 0
		
		if hasattr(page, 'children'):
			for item in page.children:
				if hasattr(item, 'heading_level'):
					section_id += 1
					sections.append({
						"section_id": f"{page.page_num}.{section_id}",
						"title": getattr(item, 'text', ''),
						"level": item.heading_level,
						"content": "",
						"page_range": {"start": page.page_num, "end": page.page_num}
					})
		
		return sections
	
	def _extract_page_tables(self, page: Any) -> List[Dict[str, Any]]:
		"""Extract tables from page."""
		tables = []
		table_id = 0
		
		if hasattr(page, 'tables'):
			for tbl in page.tables:
				table_id += 1
				tables.append({
					"table_id": f"table_{page.page_num}_{table_id}",
					"title": getattr(tbl, 'title', f"Table {table_id}"),
					"headers": getattr(tbl, 'headers', []),
					"rows": getattr(tbl, 'rows', []),
					"page": page.page_num
				})
		
		return tables
	
	def _extract_page_images(self, page: Any) -> List[Dict[str, Any]]:
		"""Extract images from page."""
		images = []
		image_id = 0
		
		if hasattr(page, 'pictures'):
			for img in page.pictures:
				image_id += 1
				images.append({
					"image_id": f"img_{page.page_num}_{image_id}",
					"description": getattr(img, 'caption', ''),
					"page": page.page_num,
					"width": getattr(img, 'width', 400),
					"height": getattr(img, 'height', 300)
				})
		
		return images
	
	def _build_sections_index(self, doc: Any) -> List[Dict[str, Any]]:
		"""Build hierarchical sections index."""
		sections = []
		
		if hasattr(doc, 'heading_hierarchy'):
			for heading in doc.heading_hierarchy:
				sections.append({
					"section_id": getattr(heading, 'id', ''),
					"title": getattr(heading, 'text', ''),
					"level": getattr(heading, 'level', 0),
					"page_range": {
						"start": getattr(heading, 'start_page', 1),
						"end": getattr(heading, 'end_page', 1)
					},
					"subsections": []
				})
		
		return sections
	
	def _build_tables_index(self, doc: Any) -> List[Dict[str, Any]]:
		"""Build tables index."""
		tables = []
		table_counter = 0
		
		if hasattr(doc, 'tables'):
			for tbl in doc.tables:
				table_counter += 1
				tables.append({
					"table_id": f"table_{table_counter}",
					"page": getattr(tbl, 'page_num', 1),
					"title": getattr(tbl, 'title', f"Table {table_counter}")
				})
		
		return tables
	
	def _count_items(self, doc: Any, item_type: str) -> int:
		"""Count items of specific type in document."""
		count = 0
		
		if item_type == 'section' and hasattr(doc, 'heading_hierarchy'):
			count = len(doc.heading_hierarchy)
		elif item_type == 'table' and hasattr(doc, 'tables'):
			count = len(doc.tables)
		elif item_type == 'picture' and hasattr(doc, 'pictures'):
			count = len(doc.pictures)
		
		return count
	
	def _store_extracted_json(
		self,
		file_id: str,
		json_structure: Dict[str, Any],
		duration_seconds: float
	) -> None:
		"""
		Store extracted JSON in database.
		
		Args:
			file_id: Document identifier
			json_structure: Extracted JSON structure
			duration_seconds: Extraction duration
		"""
		try:
			json_str = json.dumps(json_structure)
			
			extracted = ExtractedJSON(
				file_id=file_id,
				json_data=json_str
			)
			
			# Merge or create
			self.session.merge(extracted)
			self.session.commit()
			
			logger.info(f"Stored extracted JSON for {file_id}, size: {len(json_str)} bytes")
			
		except Exception as e:
			logger.error(f"Failed to store extracted JSON: {e}")
			raise
	
	def _update_extraction_status(
		self,
		file_id: str,
		status: str,
		filename: Optional[str] = None,
		duration_seconds: Optional[float] = None,
		error: Optional[str] = None
	) -> None:
		"""
		Update document metadata with extraction status.
		
		Args:
			file_id: Document identifier
			status: Status value (pending, processing, completed, failed)
			filename: Original filename
			duration_seconds: Extraction duration
			error: Error message if failed
		"""
		try:
			metadata = self.session.query(DocumentMetadata).filter_by(file_id=file_id).first()
			
			if not metadata:
				metadata = DocumentMetadata(
					file_id=file_id,
					filename=filename or "unknown"
				)
				self.session.add(metadata)
			
			metadata.extraction_status = status
			
			if status == "completed":
				metadata.extraction_timestamp = datetime.utcnow()
				metadata.extraction_duration_seconds = duration_seconds
				metadata.error_message = None
			elif status == "failed":
				metadata.error_message = error
				metadata.extraction_duration_seconds = duration_seconds
			
			self.session.commit()
			logger.info(f"Updated extraction status for {file_id}: {status}")
			
		except Exception as e:
			logger.error(f"Failed to update extraction status: {e}")
			# Don't raise - this is non-critical
	
	def get_extraction_status(self, file_id: str) -> Dict[str, Any]:
		"""
		Get current extraction status and metadata.
		
		Args:
			file_id: Document identifier
		
		Returns:
			Status dictionary with metadata
		"""
		metadata = self.session.query(DocumentMetadata).filter_by(file_id=file_id).first()
		
		if not metadata:
			return {
				"file_id": file_id,
				"status": "not_found",
				"exists": False
			}
		
		extracted = self.session.query(ExtractedJSON).filter_by(file_id=file_id).first()
		
		return {
			"file_id": file_id,
			"filename": metadata.filename,
			"status": metadata.extraction_status,
			"upload_timestamp": metadata.upload_timestamp.isoformat() if metadata.upload_timestamp else None,
			"extraction_timestamp": metadata.extraction_timestamp.isoformat() if metadata.extraction_timestamp else None,
			"extraction_duration_seconds": metadata.extraction_duration_seconds,
			"error_message": metadata.error_message,
			"cached": extracted is not None,
			"cache_size_bytes": extracted.cache_size_bytes if extracted else None,
			"cache_created_timestamp": extracted.cache_created_timestamp.isoformat() if extracted else None,
			"total_pages": extracted.total_pages if extracted else None,
			"total_sections": extracted.total_sections if extracted else None,
			"total_tables": extracted.total_tables if extracted else None,
			"total_images": extracted.total_images if extracted else None
		}
	
	def delete_cache(self, file_id: str) -> bool:
		"""
		Delete cached JSON for a document.
		
		Args:
			file_id: Document identifier
		
		Returns:
			True if deleted, False if not found
		"""
		try:
			extracted = self.session.query(ExtractedJSON).filter_by(file_id=file_id).first()
			if extracted:
				self.session.delete(extracted)
				self.session.commit()
				logger.info(f"Deleted cache for {file_id}")
				return True
			return False
		except Exception as e:
			logger.error(f"Failed to delete cache for {file_id}: {e}")
			raise
	
	def search_cached_json(
		self,
		file_id: str,
		query: str,
		context_chars: int = 100,
		max_results: int = 10
	) -> List[Dict[str, Any]]:
		"""
		Search text in cached JSON document (no re-extraction).
		
		Uses simple text search on cached data to avoid re-extracting the document.
		
		Args:
			file_id: Document identifier
			query: Search query text
			context_chars: Characters of context to return
			max_results: Maximum results to return
		
		Returns:
			List of search matches with context
		"""
		# Get cached JSON
		json_data = self._get_cached_json(file_id)
		if not json_data:
			raise FileNotFoundException(file_id)
		
		matches = []
		query_lower = query.lower()
		
		# Search in pages
		pages = json_data.get('pages', [])
		for page in pages:
			if len(matches) >= max_results:
				break
			
			# Support both old format (content) and new format (text)
			content = page.get('text') or page.get('content', '')
			
			# Support both old format (page_num) and new format (metadata.page_number)
			if 'metadata' in page and isinstance(page['metadata'], dict):
				page_num = page['metadata'].get('page_number', 1)
			else:
				page_num = page.get('page_num') or page.get('page_number', 1)
			
			# Case-insensitive search
			content_lower = content.lower()
			start = 0
			
			while len(matches) < max_results:
				pos = content_lower.find(query_lower, start)
				if pos == -1:
					break
				
				# Extract context
				context_start = max(0, pos - context_chars)
				context_end = min(len(content), pos + len(query) + context_chars)
				
				match = {
					"page_number": page_num,
					"match_text": content[pos:pos + len(query)],
					"context_before": content[context_start:pos],
					"context_after": content[pos + len(query):context_end],
					"position": pos
				}
				
				matches.append(match)
				start = pos + 1
		
		return matches
