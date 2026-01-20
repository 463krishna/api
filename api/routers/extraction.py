"""
Document Extraction Router

Handles extraction of pages, sections, tables, and text search from documents.

Uses a caching strategy where:
1. Full JSON is extracted once from PDF and cached in database
2. All subsequent operations use the cached JSON
3. No repeated PDF processing needed
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from api.exceptions import ExtractionException, FileNotFoundException
from api.db.database import SessionLocal
from api.services.extraction_service import ExtractionService
from doc_similarity.extraction import PipelineConfig

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/extraction")


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class ExtractJSONRequest(BaseModel):
	"""Request to extract and cache full JSON from PDF"""
	file_id: str = Field(..., description="Unique document ID")
	force_reextract: bool = Field(False, description="Force re-extraction even if cached")


class ExtractJSONResponse(BaseModel):
	"""Response from full JSON extraction"""
	file_id: str
	json_data: Any
	cached: bool
	total_pages: Optional[int] = None
	total_sections: Optional[int] = None
	total_tables: Optional[int] = None


class ExtractSummaryRequest(BaseModel):
	"""Request to get extraction summary"""
	file_id: str = Field(..., description="Unique document ID")


class ExtractSummaryResponse(BaseModel):
	"""Lightweight summary of extracted document"""
	file_id: str
	cached: bool
	extraction_timestamp: Optional[str] = None
	metadata: Dict[str, Any] = Field(default_factory=dict)
	content_summary: Dict[str, Any] = Field(default_factory=dict)
	extraction_time_seconds: float


class ExtractPageRequest(BaseModel):
	"""Request to extract pages"""
	file_id: str = Field(..., description="Unique document ID")
	start_page: int = Field(1, ge=1, description="Starting page (1-indexed)")
	end_page: Optional[int] = Field(None, description="Ending page (inclusive)")


class PageContent(BaseModel):
	"""Content of a single page"""
	page_number: int
	content: str
	page_height: Optional[float] = None
	page_width: Optional[float] = None


class ExtractPageResponse(BaseModel):
	"""Response from page extraction"""
	file_id: str
	total_pages: int
	extracted_pages: List[PageContent]
	extraction_time_seconds: float


class Section(BaseModel):
	"""Document section with hierarchy"""
	section_id: str
	title: str
	level: int  # 0 = main, 1 = sub, etc
	content: str
	children: List['Section'] = []
	page_range: Optional[Dict[str, int]] = None


class ExtractSectionRequest(BaseModel):
	"""Request to extract sections"""
	file_id: str = Field(..., description="Unique document ID")
	max_depth: Optional[int] = Field(None, description="Maximum nesting depth")


class ExtractSectionResponse(BaseModel):
	"""Response from section extraction"""
	file_id: str
	sections: List[Section]
	total_sections: int
	extraction_time_seconds: float


class Table(BaseModel):
	"""Extracted table data"""
	table_id: str
	title: Optional[str] = None
	headers: List[str]
	rows: List[List[str]]
	page_number: Optional[int] = None


class ExtractTableRequest(BaseModel):
	"""Request to extract tables"""
	file_id: str = Field(..., description="Unique document ID")
	include_formatting: bool = Field(True, description="Include table formatting info")


class ExtractTableResponse(BaseModel):
	"""Response from table extraction"""
	file_id: str
	tables: List[Table]
	total_tables: int
	extraction_time_seconds: float


class SearchTextRequest(BaseModel):
	"""Request to search text in document"""
	file_id: str = Field(..., description="Unique document ID")
	query: str = Field(..., min_length=1, description="Search query")
	context_chars: int = Field(100, ge=0, le=500, description="Context characters around match")
	max_results: int = Field(10, ge=1, le=100, description="Maximum number of results")


class SearchMatch(BaseModel):
	"""Single search match result"""
	page_number: int
	match_text: str
	context_before: str
	context_after: str
	position: int


class SearchTextResponse(BaseModel):
	"""Response from text search"""
	file_id: str
	query: str
	total_matches: int
	matches: List[SearchMatch]
	search_time_seconds: float


class CacheStatusResponse(BaseModel):
	"""Cache status information"""
	file_id: str
	filename: str
	status: str  # pending, processing, completed, failed, not_found
	cached: bool
	extraction_timestamp: Optional[str] = None
	extraction_duration_seconds: Optional[float] = None
	cache_size_bytes: Optional[int] = None
	total_pages: Optional[int] = None
	total_sections: Optional[int] = None
	total_tables: Optional[int] = None
	total_images: Optional[int] = None
	error_message: Optional[str] = None


# ============================================================================
# MAIN EXTRACTION ENDPOINT - JSON EXTRACTION AND CACHING
# ============================================================================

@router.post(
	"/json",
	response_model=ExtractJSONResponse,
	summary="Extract full JSON structure (⚠️ Large Response)",
	description="""
	# Extract Full JSON (Primary Extraction Endpoint)
	
	⚠️ **WARNING**: This endpoint returns the complete extracted JSON which can be **very large** (10MB+ for multi-page documents).
	
	**This may freeze your browser in Swagger UI!**
	
	---
	
	## Recommended Alternatives
	
	✅ **Better Options:**
	- Use `/extraction/summary` to get metadata and statistics only
	- Use `/extraction/pages`, `/extraction/sections`, or `/extraction/tables` for specific data
	- Only use this endpoint if you need the complete structure
	
	---
	
	## What This Does
	
	1. **First Call**: Extracts all content from PDF and stores JSON in database
	2. **Subsequent Calls**: Returns cached JSON (instant response)
	3. **Force Re-extract**: Use `force_reextract: true` to re-process
	
	This is the **primary extraction endpoint** - all other extraction endpoints depend on this cached JSON.
	
	---
	
	## Request Body
	
	**Required Fields:**
	- `file_id` (string): Document ID from `/documents/upload`
	
	**Optional Fields:**
	- `force_reextract` (bool, default: false): Force re-extraction even if cached
	
	**Example Request:**
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "force_reextract": false
	}
	```
	
	---
	
	## Response Structure
	
	**Response Fields:**
	- `file_id` (string): Document identifier
	- `json_data` (object): Complete extracted JSON structure
	  - `metadata`: Document metadata (pages, dimensions, etc.)
	  - `pages`: Array of page objects with text content
	  - `sections_index`: Hierarchical section structure
	  - `tables_index`: Array of table objects with cells
	  - `images_index`: Array of image objects
	  - `content_summary`: Statistics (total sections, tables, etc.)
	  - `extraction_timestamp`: When extraction was performed
	- `cached` (bool): Whether result was from cache or freshly extracted
	- `total_pages` (int): Number of pages in document
	- `total_sections` (int): Number of sections found
	- `total_tables` (int): Number of tables found
	
	**Example Response (Simplified):**
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "json_data": {
	    "metadata": {
	      "total_pages": 45,
	      "pdf_version": "1.7",
	      "producer": "Adobe PDF Library"
	    },
	    "pages": [...],
	    "sections_index": {...},
	    "tables_index": [...],
	    "content_summary": {
	      "total_sections": 12,
	      "total_tables": 8,
	      "total_images": 5
	    }
	  },
	  "cached": false,
	  "total_pages": 45,
	  "total_sections": 12,
	  "total_tables": 8
	}
	```
	
	---
	
	## Extraction Pipeline
	
	The extraction includes:
	1. ✅ **Page Text**: Full text content from each page
	2. ✅ **Sections**: Hierarchical document structure with headings
	3. ✅ **Tables**: Tabular data with cell positions
	4. ✅ **Images**: Image locations and metadata
	5. ✅ **Metadata**: Document properties and statistics
	
	---
	
	## Caching Behavior
	
	- **First extraction**: Processes PDF and stores in database (slow)
	- **Subsequent calls**: Returns cached data (fast)
	- **Cache key**: file_id
	- **Force refresh**: Set `force_reextract: true`
	
	---
	
	## Error Responses
	
	**404 Not Found** - PDF file not found
	```json
	{
	  "detail": "PDF file not found",
	  "file_id": "invalid_file_id"
	}
	```
	
	**500 Internal Server Error** - Extraction failed
	```json
	{
	  "detail": "Failed to extract full JSON",
	  "file_id": "59a006f72d09_1768279753763",
	  "error": "Error details"
	}
	```
	
	---
	
	## Performance Notes
	
	- **Large Documents**: May take 10-30 seconds for first extraction
	- **Cached Requests**: Return in <1 second
	- **Response Size**: Can be 10-50 MB for large documents
	- **Timeout**: Consider 60-120 second timeout for large PDFs
	
	---
	
	## Next Steps
	
	After extraction:
	1. ✅ **Verify**: Use `/extraction/summary` to check extraction success
	2. ✅ **Query Data**: Use `/extraction/pages`, `/sections`, `/tables` as needed
	3. ✅ **Compare**: Use `/comparison/documents` to compare with other documents
	
	---
	
	## Best Practices
	
	1. **Use Summary First**: Call `/extraction/summary` to verify extraction
	2. **Avoid in Browser**: Don't call this in Swagger UI for large documents
	3. **Use Targeted Endpoints**: Use `/pages`, `/sections`, `/tables` instead
	4. **Cache Wisely**: Extraction is expensive, use cached results
	5. **Monitor Size**: Check content_summary before fetching full JSON
	""",
	status_code=status.HTTP_200_OK,
	tags=["Extraction"]
)
async def extract_full_json(request: ExtractJSONRequest) -> ExtractJSONResponse:
	"""
	Extract complete document structure from PDF and cache for reuse.
	
	Benefits:
	- Single extraction per document
	- Fast subsequent requests
	- Consistent data across all endpoints
	- Metadata tracking
	
	Args:
		request: Extraction request with file_id and pdf_path
	
	Returns:
		Extracted JSON structure with cache status
	"""
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		
		# Get or extract JSON
		json_data, is_cached = service.get_or_extract_json(
			file_id=request.file_id,
			force_reextract=request.force_reextract
		)
		
		return ExtractJSONResponse(
			file_id=request.file_id,
			json_data=json_data,
			cached=is_cached,
			total_pages=json_data.get('metadata', {}).get('total_pages'),
			total_sections=json_data.get('content_summary', {}).get('total_sections'),
			total_tables=json_data.get('content_summary', {}).get('total_tables')
		)
		
	except FileNotFoundException as e:
		logger.error(f"File not found: {e}")
		raise ExtractionException(
			message="PDF file not found",
			details={"file_id": request.file_id}
		)
	except Exception as e:
		logger.error(f"Full JSON extraction failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to extract full JSON",
			details={"file_id": request.file_id, "error": str(e)}
		)
	finally:
		session.close()


@router.post(
	"/summary",
	response_model=ExtractSummaryResponse,
	summary="Get extraction summary (✅ Recommended)",
	description="""
	# Get Extraction Summary
	
	✅ **RECOMMENDED**: Get a lightweight summary of extracted document without heavy data.
	
	This is **much faster and lighter** than `/extraction/json` and won't freeze the browser.
	
	---
	
	## What This Returns
	
	- ✅ Document metadata (pages, dimensions, PDF version, etc.)
	- ✅ Content statistics (sections, tables, images counts)
	- ✅ Extraction status and timestamp
	- ✅ File information
	- ❌ NO heavy page/section/table content
	
	---
	
	## Request Body
	
	**Required Fields:**
	- `file_id` (string): Document ID from `/documents/upload`
	
	**Example Request:**
	```json
	{
	  "file_id": "59a006f72d09_1768279753763"
	}
	```
	
	---
	
	## Response Structure
	
	**Response Fields:**
	- `file_id` (string): Document identifier
	- `cached` (bool): Whether JSON is already extracted
	- `extraction_timestamp` (string): When extraction was performed
	- `metadata` (object): Document metadata
	  - `total_pages` (int): Number of pages
	  - `pdf_version` (string): PDF version
	  - `producer` (string): PDF producer software
	  - `page_dimensions` (object): Page width/height
	- `content_summary` (object): Content statistics
	  - `total_sections` (int): Number of sections
	  - `total_tables` (int): Number of tables
	  - `total_images` (int): Number of images
	  - `total_chars` (int): Total character count
	- `extraction_time_seconds` (float): Time taken for this request
	
	**Example Response:**
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "cached": true,
	  "extraction_timestamp": "2026-01-14T10:35:22.123456",
	  "metadata": {
	    "total_pages": 45,
	    "pdf_version": "1.7",
	    "producer": "Adobe PDF Library 15.0",
	    "page_dimensions": {
	      "width": 612.0,
	      "height": 792.0
	    }
	  },
	  "content_summary": {
	    "total_sections": 12,
	    "total_tables": 8,
	    "total_images": 5,
	    "total_chars": 125678
	  },
	  "extraction_time_seconds": 0.123
	}
	```
	
	---
	
	## Use Cases
	
	1. **Verify Extraction**: Check if document was extracted successfully
	2. **Get Statistics**: See how many pages, sections, tables without downloading full data
	3. **UI Display**: Show document overview in UI
	4. **Decision Making**: Decide which extraction endpoints to call based on content
	
	---
	
	## Behavior
	
	- **If Not Extracted**: Automatically triggers extraction and caches result
	- **If Already Cached**: Returns summary instantly
	- **Lightweight**: Response is always small (< 10 KB)
	
	---
	
	## Error Responses
	
	**404 Not Found** - PDF file not found
	```json
	{
	  "detail": "PDF file not found",
	  "file_id": "invalid_file_id"
	}
	```
	
	**500 Internal Server Error** - Summary extraction failed
	```json
	{
	  "detail": "Failed to get extraction summary",
	  "file_id": "59a006f72d09_1768279753763",
	  "error": "Error details"
	}
	```
	
	---
	
	## Best Practices
	
	1. **Call First**: Always call this before other extraction endpoints
	2. **Check Cached**: Use `cached` field to know if extraction is complete
	3. **Monitor Stats**: Use content_summary to decide what to extract
	4. **Fast Verification**: Perfect for health checks and status monitoring
	
	---
	
	## Next Steps
	
	Based on summary, call specific extraction endpoints:
	- **Pages**: `POST /extraction/pages` if you need page content
	- **Sections**: `POST /extraction/sections` if total_sections > 0
	- **Tables**: `POST /extraction/tables` if total_tables > 0
	- **Search**: `POST /extraction/search` to find specific text
	""",
	status_code=status.HTTP_200_OK,
	tags=["Extraction"]
)
async def extract_summary(request: ExtractSummaryRequest) -> ExtractSummaryResponse:
	"""
	Get lightweight summary of extracted document.
	
	This endpoint returns only metadata and statistics, without the heavy
	page/section/table content that can make responses very large.
	"""
	start_time = time.time()
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		
		# Check if JSON is cached
		json_data = service._get_cached_json(request.file_id)
		
		if not json_data:
			# Need to extract first
			json_data, is_cached = service.get_or_extract_json(
				file_id=request.file_id,
				force_reextract=False
			)
		else:
			is_cached = True
		
		extraction_time = time.time() - start_time
		
		# Return only lightweight data
		return ExtractSummaryResponse(
			file_id=request.file_id,
			cached=is_cached,
			extraction_timestamp=json_data.get('extraction_timestamp'),
			metadata=json_data.get('metadata', {}),
			content_summary=json_data.get('content_summary', {}),
			extraction_time_seconds=extraction_time
		)
		
	except FileNotFoundException as e:
		logger.error(f"File not found: {e}")
		raise ExtractionException(
			message="PDF file not found",
			details={"file_id": request.file_id}
		)
	except Exception as e:
		logger.error(f"Summary extraction failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to get extraction summary",
			details={"file_id": request.file_id, "error": str(e)}
		)
	finally:
		session.close()


# ============================================================================
# DEPENDENT ENDPOINTS - USE CACHED JSON
# ============================================================================

@router.post(
	"/pages",
	response_model=ExtractPageResponse,
	summary="Extract pages from document",
	description="""
	# Extract Pages
	
	Extract specific page range from cached document JSON.
	
	**Prerequisites:** Document must be extracted via `/extraction/json` or `/extraction/summary` first.
	
	---
	
	## Request Body
	
	- `file_id` (string, required): Document identifier
	- `start_page` (int, required): Starting page number (1-indexed)
	- `end_page` (int, optional): Ending page number (inclusive). If not provided, only start_page is extracted
	
	## Example
	
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "start_page": 1,
	  "end_page": 5
	}
	```
	
	## Response
	
	Returns page content with text, dimensions, and page numbers.
	""",
	tags=["Extraction"]
)
async def extract_pages(request: ExtractPageRequest) -> ExtractPageResponse:
	"""
	Extract specific pages from cached document JSON.
	
	Note: Requires prior extraction via /extraction/json endpoint.
	"""
	start_time = time.time()
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		json_data = service._get_cached_json(request.file_id)
		
		if not json_data:
			raise FileNotFoundException(request.file_id)
		
		# Extract page range
		start = request.start_page
		end = request.end_page or start
		extracted_pages = []
		
		for page in json_data.get('pages', []):
			# Support both old format (page_num) and new format (metadata.page_number)
			if isinstance(page, dict):
				if 'metadata' in page and isinstance(page['metadata'], dict):
					page_num = page['metadata'].get('page_number')
				else:
					page_num = page.get('page_num') or page.get('page_number')
				
				if page_num is not None and start <= page_num <= end:
					# Extract content - support both 'text' and 'content' fields
					content = page.get('text') or page.get('content', '')
					height = page.get('height')
					width = page.get('width')
					
					# If metadata exists, try to get dimensions from there
					if 'metadata' in page and isinstance(page['metadata'], dict):
						metadata = page['metadata']
						if 'dimensions' in metadata:
							dims = metadata['dimensions']
							height = dims.get('height', height)
							width = dims.get('width', width)
					
					extracted_pages.append(PageContent(
						page_number=page_num,
						content=content,
						page_height=height,
						page_width=width
					))
		
		extraction_time = time.time() - start_time
		
		return ExtractPageResponse(
			file_id=request.file_id,
			total_pages=json_data['metadata'].get('total_pages', 0),
			extracted_pages=extracted_pages,
			extraction_time_seconds=extraction_time
		)
		
	except FileNotFoundException:
		raise
	except Exception as e:
		logger.error(f"Page extraction failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to extract pages",
			details={"file_id": request.file_id, "error": str(e)}
		)
	finally:
		session.close()


@router.post(
	"/sections",
	response_model=ExtractSectionResponse,
	summary="Extract document sections",
	description="""
	# Extract Sections
	
	Extract hierarchical document sections and headings from cached document.
	
	**Prerequisites:** Document must be extracted first.
	
	---
	
	## Request Body
	
	- `file_id` (string, required): Document identifier
	- `max_depth` (int, optional): Maximum nesting depth (e.g., 1 = top-level only, 3 = up to 3 levels)
	
	## Example
	
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "max_depth": 2
	}
	```
	
	## Response
	
	Returns hierarchical section structure with titles, content, levels, and page ranges.
	
	## Section Levels
	
	- Level 0: Main sections (Introduction, Methodology)
	- Level 1: Subsections (Data Collection, Analysis)
	- Level 2+: Deeper nesting
	""",
	tags=["Extraction"]
)
async def extract_sections(request: ExtractSectionRequest) -> ExtractSectionResponse:
	"""
	Extract document sections from cached JSON.
	
	Note: Requires prior extraction via /extraction/json endpoint.
	"""
	start_time = time.time()
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		json_data = service._get_cached_json(request.file_id)
		
		if not json_data:
			raise FileNotFoundException(request.file_id)
		
		# Get sections from index - now it's a hierarchical structure
		sections_data = json_data.get('sections_index', {})
		
		# Helper function to flatten hierarchical sections into a list
		def flatten_sections(section, max_depth=None, current_depth=0):
			"""Recursively flatten section hierarchy into a list"""
			if not section or not isinstance(section, dict):
				return []
			
			sections = []
			
			# Check if we should include this section based on max_depth
			if max_depth is None or current_depth <= max_depth:
				# Map field names to match API schema
				page_range_list = section.get('page_range', [])
				page_range_dict = None
				if page_range_list and len(page_range_list) == 2:
					page_range_dict = {
						"start": page_range_list[0],
						"end": page_range_list[1]
					}
				
				# Add current section with field name mapping
				section_copy = {
					'section_id': section.get('section_id', ''),
					'title': section.get('heading', ''),  # Map 'heading' to 'title'
					'level': section.get('level', 0),
					'content': section.get('text_content', ''),  # Map 'text_content' to 'content'
					'children': [],  # Will be populated below if needed
					'page_range': page_range_dict
				}
				sections.append(section_copy)
			
			# Process children if they exist and we haven't exceeded max_depth
			if 'children' in section and section['children']:
				if max_depth is None or current_depth < max_depth:
					for child in section['children']:
						sections.extend(flatten_sections(child, max_depth, current_depth + 1))
			
			return sections
		
		# Flatten the hierarchical structure
		sections_list = flatten_sections(sections_data, request.max_depth if request.max_depth else None)
		
		extraction_time = time.time() - start_time
		
		logger.info(f"Extracted {len(sections_list)} sections from {request.file_id}")
		
		return ExtractSectionResponse(
			file_id=request.file_id,
			sections=sections_list,  # type: ignore
			total_sections=len(sections_list),
			extraction_time_seconds=extraction_time
		)
		
	except FileNotFoundException:
		raise
	except Exception as e:
		logger.error(f"Section extraction failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to extract sections",
			details={"file_id": request.file_id, "error": str(e)}
		)
	finally:
		session.close()


@router.post(
	"/tables",
	response_model=ExtractTableResponse,
	summary="Extract tables from document",
	description="""
	# Extract Tables
	
	Extract all tables and tabular data from cached document.
	
	**Prerequisites:** Document must be extracted first.
	
	---
	
	## Request Body
	
	- `file_id` (string, required): Document identifier
	
	## Example
	
	```json
	{
	  "file_id": "59a006f72d09_1768279753763"
	}
	```
	
	## Response
	
	Returns array of tables with:
	- **headers**: Column headers (first row)
	- **rows**: Data rows
	- **page_number**: Which page table appears on
	- **table_id**: Unique identifier
	- **caption**: Table caption if present
	
	## Use Cases
	
	- Extract financial tables
	- Get comparison tables
	- Process tabular data
	""",
	tags=["Extraction"]
)
async def extract_tables(request: ExtractTableRequest) -> ExtractTableResponse:
	"""
	Extract tables from cached document JSON.
	
	Note: Requires prior extraction via /extraction/json endpoint.
	"""
	start_time = time.time()
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		json_data = service._get_cached_json(request.file_id)
		
		if not json_data:
			raise FileNotFoundException(request.file_id)
		
		# Get tables from index
		tables_index = json_data.get('tables_index', [])
		
		# Convert tables from cells format to headers/rows format
		formatted_tables = []
		for table in tables_index:
			cells = table.get('cells', [])
			
			# Extract headers (first row) and rows (remaining rows)
			headers = []
			rows = []
			
			if cells:
				# First row becomes headers
				if len(cells) > 0:
					headers = [cell.get('text', '') for cell in cells[0]]
				
				# Remaining rows
				if len(cells) > 1:
					for row in cells[1:]:
						rows.append([cell.get('text', '') for cell in row])
			
			formatted_tables.append({
				'headers': headers,
				'rows': rows,
				'page_number': table.get('page_number'),
				'table_id': table.get('table_id'),
				'caption': table.get('caption', '')
			})
		
		extraction_time = time.time() - start_time
		
		logger.info(f"Extracted {len(formatted_tables)} tables from {request.file_id}")
		
		return ExtractTableResponse(
			file_id=request.file_id,
			tables=formatted_tables,  # type: ignore
			total_tables=len(formatted_tables),
			extraction_time_seconds=extraction_time
		)
		
	except FileNotFoundException:
		raise
	except Exception as e:
		logger.error(f"Table extraction failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to extract tables",
			details={"file_id": request.file_id, "error": str(e)}
		)
	finally:
		session.close()


@router.post(
	"/search",
	response_model=SearchTextResponse,
	summary="Search text in document",
	description="""
	# Search Text
	
	Full-text search within cached document with context extraction.
	
	**Prerequisites:** Document must be extracted first.
	
	---
	
	## Request Body
	
	- `file_id` (string, required): Document identifier
	- `query` (string, required): Text to search for
	- `context_chars` (int, default: 100): Characters of context before/after match
	- `max_results` (int, default: 100): Maximum matches to return
	
	## Example
	
	```json
	{
	  "file_id": "59a006f72d09_1768279753763",
	  "query": "revenue",
	  "context_chars": 100,
	  "max_results": 50
	}
	```
	
	## Response
	
	Returns matches with:
	- **page_number**: Which page match appears on
	- **position**: Character offset in document
	- **context_before**: Text before match
	- **matched_text**: The matched text
	- **context_after**: Text after match
	
	## Features
	
	- Case-insensitive matching
	- Context extraction
	- Page tracking
	- Position tracking
	""",
	tags=["Extraction"]
)
async def search_text(request: SearchTextRequest) -> SearchTextResponse:
	"""
	Search for text within cached document JSON.
	
	Note: Requires prior extraction via /extraction/json endpoint.
	"""
	start_time = time.time()
	session = SessionLocal()
	try:
		service = ExtractionService(session)
		
		# Search in cached JSON
		matches = service.search_cached_json(
			file_id=request.file_id,
			query=request.query,
			context_chars=request.context_chars,
			max_results=request.max_results
		)
		
		search_time = time.time() - start_time
		
		logger.info(f"Found {len(matches)} matches for '{request.query}' in {request.file_id}")
		
		return SearchTextResponse(
			file_id=request.file_id,
			query=request.query,
			total_matches=len(matches),
			matches=matches,  # type: ignore
			search_time_seconds=search_time
		)
		
	except FileNotFoundException:
		raise
	except Exception as e:
		logger.error(f"Text search failed: {str(e)}", exc_info=True)
		raise ExtractionException(
			message="Failed to search text",
			details={"file_id": request.file_id, "query": request.query, "error": str(e)}
		)
	finally:
		session.close()


# ============================================================================
# Extract Pages Endpoint (now uses cached JSON)
# ============================================================================
