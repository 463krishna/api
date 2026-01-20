"""
Document Comparison Router

Handles document comparison with color-coded diff visualization support.

Provides 4 comparison modes:
1. Page-wise: Compare documents page by page
2. Section-wise: Compare specific sections by heading query
3. Table-wise: Compare tables containing specific query
4. String-wise: Compare occurrences of specific text string

All modes return similarity scores and optional diff segments for visualization.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from api.exceptions import ComparisonException, FileNotFoundException
from api.db.database import SessionLocal
from api.services.comparison_service import ComparisonService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/comparison")


# Pydantic Models
class DiffSegment(BaseModel):
    """Single diff segment for color-coded visualization"""
    operation: Literal["equal", "delete", "insert", "replace"] = Field(
        ..., 
        description="Operation type: equal (both), delete (only in doc1), insert (only in doc2), replace (modified)"
    )
    text: str = Field(..., description="Text content of segment")
    position: Dict[str, Any] = Field(default_factory=dict, description="Position metadata")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class SimilarityScore(BaseModel):
    """Similarity metrics across different dimensions"""
    structural: float = Field(..., ge=0, le=1, description="Structural similarity")
    content: float = Field(..., ge=0, le=1, description="Content similarity (TF-IDF)")
    lexical: float = Field(..., ge=0, le=1, description="Lexical similarity (Jaccard)")
    semantic: float = Field(..., ge=0, le=1, description="Semantic similarity (N-gram)")
    embedding: float = Field(..., ge=0, le=1, description="Embedding-based similarity")
    overall: float = Field(..., ge=0, le=1, description="Overall weighted similarity")


class ComparisonResult(BaseModel):
    """Result for single comparison unit"""
    item_type: str = Field(..., description="Type: page, section, table, string, etc")
    item_id: str = Field(..., description="Unique identifier for item")
    similarity: SimilarityScore = Field(..., description="Similarity scores")
    segments: Optional[List[DiffSegment]] = Field(None, description="Diff segments for visualization")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ComparisonDocumentsRequest(BaseModel):
	"""Request to compare two documents"""
	file_id_1: str = Field(..., description="First document ID (from /documents/upload)")
	file_id_2: str = Field(..., description="Second document ID (from /documents/upload)")
	mode: Literal["page", "section", "table", "string", "all"] = Field(
		"page",
		description="""Comparison mode:
		- page: Compare documents page-by-page (DEFAULT, no query needed)
		- section: Compare specific sections by heading (requires query)
		- table: Compare tables containing query text (requires query)
		- string: Compare all occurrences of query text (requires query)
		- all: Run all 4 comparisons (requires query for section/table/string)"""
	)
	query: Optional[str] = Field(
		None,
		description="""Query string for targeted comparison:
		- section mode: Heading text to find (e.g., "Introduction", "Methodology")
		- table mode: Cell content to search (e.g., "Total", "Q1 2024")
		- string mode: Any text to find and compare (e.g., "quarterly revenue")
		- all mode: Used for section/table/string comparisons
		- page mode: Not required (compares all pages)""",
		examples=["Introduction", "Total Revenue", "quarterly report"]
	)
class ComparisonResponse(BaseModel):
    """Response from document comparison"""
    file_id_1: str
    file_id_2: str
    mode: str
    total_comparisons: int
    results: List[ComparisonResult]
    comparison_time_seconds: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BatchComparisonRequest(BaseModel):
    """Request to compare multiple document pairs"""
    comparisons: List[ComparisonDocumentsRequest] = Field(..., max_items=100)


class BatchComparisonResponse(BaseModel):
    """Response from batch comparison"""
    total_comparisons: int
    results: List[ComparisonResponse]
    total_time_seconds: float


# Compare Documents Endpoint
@router.post(
    "/documents",
    response_model=ComparisonResponse,
    summary="Compare two documents with multiple modes",
    description="""
    # Compare Two Documents
    
    Compare two cached documents using various comparison modes with detailed similarity scores and diff segments.
    
    ---
    
    ## Prerequisites
    
    1. ✅ Both documents must be uploaded via `/documents/upload`
    2. ✅ Both documents must be extracted via `/extraction/json` or `/extraction/summary`
    3. ✅ Documents must have valid cached JSON in database
    
    ---
    
    ## Request Body
    
    **Required Fields:**
    - `file_id_1` (string): First document ID from upload response
    - `file_id_2` (string): Second document ID from upload response
    - `mode` (string): Comparison mode - one of: `page`, `section`, `table`, `string`, `all`
    
    **Optional Fields:**
    - `query` (string): Search query - **REQUIRED** for `section`, `table`, `string`, and `all` modes
    
    ---
    
    ## Comparison Modes
    
    ### 1. 📄 **Page Mode** (Default)
    - **Query Required:** ❌ No
    - **Description:** Compares documents page-by-page with full diff segments
    - **Use Case:** General document comparison, version control, contract reviews
    - **Returns:** Similarity scores + diff segments for each page pair
    - **Request Example:**
    ```json
    {
      "file_id_1": "59a006f72d09_1768279753763",
      "file_id_2": "d612d8e26ffb_1768279764916",
      "mode": "page"
    }
    ```
    - **Response Structure:**
    ```json
    {
      "results": [{
        "item_type": "page",
        "item_id": "page_1_vs_1",
        "similarity": {
          "structural": 0.95,
          "content": 0.89,
          "lexical": 0.92,
          "semantic": 0.88,
          "embedding": 0.91,
          "overall": 0.90
        },
        "segments": [
          {"operation": "equal", "text": "Introduction\n\n", "position": {...}},
          {"operation": "delete", "text": "old content", "position": {...}},
          {"operation": "insert", "text": "new content", "position": {...}}
        ],
        "metadata": {
          "page_doc1": 1,
          "page_doc2": 1,
          "char_count_diff": 150,
          "word_count_diff": 25,
          "edit_distance": 45
        }
      }]
    }
    ```
    
    ### 2. 📑 **Section Mode**
    - **Query Required:** ✅ Yes - section heading to find
    - **Description:** Finds and compares sections with matching headings (fuzzy match with 70% threshold)
    - **Use Case:** Compare specific sections across documents (Introduction, Methodology, Conclusion)
    - **Query Examples:** `"Introduction"`, `"Executive Summary"`, `"Financial Results"`
    - **Returns:** Matched sections with similarity scores and content diffs
    - **Request Example:**
    ```json
    {
      "file_id_1": "59a006f72d09_1768279753763",
      "file_id_2": "d612d8e26ffb_1768279764916",
      "mode": "section",
      "query": "Methodology"
    }
    ```
    - **Response Structure:**
    ```json
    {
      "results": [{
        "item_type": "section",
        "item_id": "section_Methodology",
        "similarity": {
          "overall": 0.87
        },
        "segments": [
          {"operation": "equal", "text": "Research approach...", "position": {...}},
          {"operation": "replace", "text": "updated method", "position": {...}}
        ],
        "metadata": {
          "query": "Methodology",
          "doc1_matches": 1,
          "doc2_matches": 1,
          "paired_matches": 1,
          "matched_headings_doc1": ["Methodology"],
          "matched_headings_doc2": ["Research Methodology"],
          "segments_count": 15,
          "edit_distance": 234
        }
      }]
    }
    ```
    
    ### 3. 📊 **Table Mode**
    - **Query Required:** ✅ Yes - cell content to search
    - **Description:** Finds tables containing query text and compares structure + content
    - **Use Case:** Compare financial tables, data grids, comparison tables
    - **Query Examples:** `"Total Revenue"`, `"Q1 2024"`, `"Bidder Details"`
    - **Returns:** Matching cells, table structure comparison, cell-level diffs
    - **Request Example:**
    ```json
    {
      "file_id_1": "59a006f72d09_1768279753763",
      "file_id_2": "d612d8e26ffb_1768279764916",
      "mode": "table",
      "query": "Bidder Details"
    }
    ```
    - **Response Structure:**
    ```json
    {
      "results": [{
        "item_type": "table",
        "item_id": "table_Bidder Details",
        "similarity": {
          "structural": 0.75,
          "overall": 0.75
        },
        "metadata": {
          "query": "Bidder Details",
          "doc1_matches": 3,
          "doc2_matches": 1,
          "structure_similarity": 0.75,
          "row_count_diff": -11,
          "col_count_diff": -2,
          "cell_changes": 42,
          "matching_cells_doc1": [
            {
              "table_id": 0,
              "row": 1,
              "col": 2,
              "cell_value": "Bidder Details",
              "match_position": [0, 14]
            }
          ],
          "matching_cells_doc2": [...],
          "cell_diffs": [
            {
              "position": {"row": 0, "col": 1},
              "similarity": 0.65,
              "edit_distance": 12,
              "segments": [...]
            }
          ]
        }
      }]
    }
    ```
    
    ### 4. 🔍 **String Mode**
    - **Query Required:** ✅ Yes - text string to find
    - **Description:** Finds all occurrences of query text and compares surrounding context
    - **Use Case:** Track specific terms, acronyms, key phrases across documents
    - **Query Examples:** `"NRL"`, `"quarterly revenue"`, `"ISO 9001"`
    - **Returns:** All occurrences with position, page number, context before/after
    - **Request Example:**
    ```json
    {
      "file_id_1": "59a006f72d09_1768279753763",
      "file_id_2": "d612d8e26ffb_1768279764916",
      "mode": "string",
      "query": "NRL"
    }
    ```
    - **Response Structure:**
    ```json
    {
      "results": [{
        "item_type": "string",
        "item_id": "string_NRL",
        "similarity": {
          "overall": 0.85
        },
        "metadata": {
          "query": "NRL",
          "doc1_occurrences": 169,
          "doc2_occurrences": 119,
          "avg_context_similarity": 0.85,
          "occurrences_doc1": [
            {
              "position": 1234,
              "page_number": 5,
              "context_before": "...as per ",
              "matched_text": "NRL",
              "context_after": " guidelines..."
            }
          ],
          "occurrences_doc2": [...],
          "context_similarities": [
            {"overall": 0.92},
            {"overall": 0.78}
          ]
        }
      }]
    }
    ```
    
    ### 5. 🎯 **All Mode**
    - **Query Required:** ✅ Yes - used for section/table/string modes
    - **Description:** Runs all 4 comparison modes in sequence
    - **Use Case:** Comprehensive document analysis
    - **Returns:** Combined results from page, section, table, and string comparisons
    - **Request Example:**
    ```json
    {
      "file_id_1": "59a006f72d09_1768279753763",
      "file_id_2": "d612d8e26ffb_1768279764916",
      "mode": "all",
      "query": "Introduction"
    }
    ```
    
    ---
    
    ## Response Fields
    
    **Top-Level Fields:**
    - `file_id_1` (string): First document ID
    - `file_id_2` (string): Second document ID
    - `mode` (string): Comparison mode used
    - `total_comparisons` (int): Number of comparison results
    - `results` (array): Array of comparison results
    - `comparison_time_seconds` (float): Total execution time
    - `metadata` (object): Additional metadata
    
    **Result Object Fields:**
    - `item_type` (string): Type of comparison - page, section, table, or string
    - `item_id` (string): Unique identifier
    - `similarity` (object): Multi-dimensional similarity scores (0-1)
      - `structural`: Structure/hierarchy similarity
      - `content`: Text content similarity (TF-IDF cosine)
      - `lexical`: Token overlap (Jaccard)
      - `semantic`: N-gram similarity
      - `embedding`: Semantic embedding similarity
      - `overall`: Weighted average (primary metric)
    - `segments` (array|null): Diff segments for visualization
      - `operation`: "equal", "delete", "insert", "replace"
      - `text`: Content text
      - `position`: Position information
    - `metadata` (object): Mode-specific metadata
    
    ---
    
    ## Color Coding for Diff Visualization
    
    - ⚪ **equal**: Content exists in both documents → White (#ffffff)
    - 🔴 **delete**: Content only in document 1 → Red (#fee2e2)
    - 🟡 **insert**: Content only in document 2 → Yellow (#fef3c7)
    - 🟠 **replace**: Modified content between documents → Orange (#fed7aa)
    
    ---
    
    ## Error Responses
    
    **404 Not Found** - Document not found in cache
    ```json
    {
      "detail": "Document not found",
      "file_id": "invalid_id"
    }
    ```
    
    **400 Bad Request** - Query required but not provided
    ```json
    {
      "detail": "Query required for section mode",
      "mode": "section",
      "hint": "Provide a query string for section/table/string/all modes"
    }
    ```
    
    **500 Internal Server Error** - Comparison failed
    ```json
    {
      "detail": "Comparison failed",
      "error": "Error message"
    }
    ```
    """,
    status_code=status.HTTP_200_OK,
    tags=["Comparison"]
)
async def compare_documents(request: ComparisonDocumentsRequest) -> ComparisonResponse:
    """
    Compare two documents using the DocumentComparator engine.
    
    Supports multiple comparison modes with similarity scores and diff segments.
    
    Args:
        request: Comparison request with two document IDs, mode, and optional query
    
    Returns:
        Comparison results with similarity scores and diff segments
    
    Raises:
        FileNotFoundException: If documents don't exist in cache
        ComparisonException: If comparison fails
    """
    session = SessionLocal()
    try:
        service = ComparisonService(session)
        
        # Validate query requirement for certain modes
        if request.mode in ["section", "table", "string", "all"] and not request.query:
            raise ComparisonException(
                message=f"Query required for {request.mode} mode",
                details={
                    "mode": request.mode,
                    "hint": "Provide a query string for section/table/string/all modes"
                }
            )
        
        # Execute comparison using service
        comparison_result, execution_time = service.compare_documents(
            file_id_1=request.file_id_1,
            file_id_2=request.file_id_2,
            mode=request.mode,
            query=request.query
        )
        
        # Transform engine result to API response
        api_results = _transform_comparison_result(comparison_result, request.mode)
        
        return ComparisonResponse(
            file_id_1=request.file_id_1,
            file_id_2=request.file_id_2,
            mode=request.mode,
            total_comparisons=len(api_results),
            results=api_results,
            comparison_time_seconds=execution_time,
            metadata={
                "doc1_path": comparison_result.doc1_path,
                "doc2_path": comparison_result.doc2_path
            }
        )
        
    except FileNotFoundException:
        raise
    except ComparisonException:
        raise
    except Exception as e:
        logger.error(f"Comparison failed: {str(e)}", exc_info=True)
        raise ComparisonException(
            message="Document comparison failed",
            details={
                "file_id_1": request.file_id_1,
                "file_id_2": request.file_id_2,
                "mode": request.mode,
                "error": str(e)
            }
        )
    finally:
        session.close()


# ============================================================================
# JSON OBJECT COMPARISON
# ============================================================================

class CompareJSONRequest(BaseModel):
    """Request to compare two JSON objects directly"""
    page_json_1: Dict[str, Any] = Field(..., description="First JSON object to compare")
    page_json_2: Dict[str, Any] = Field(..., description="Second JSON object to compare")
    include_structural_diff: bool = Field(True, description="Include structural differences")
    include_text_diff: bool = Field(True, description="Include text differences")


class JSONComparisonMetrics(BaseModel):
    """Similarity metrics for JSON comparison"""
    text_similarity: float = Field(..., description="Text content similarity (cosine)")
    jaccard_similarity: float = Field(..., description="Word overlap similarity")
    levenshtein_similarity: float = Field(..., description="Edit distance similarity")
    structural_similarity: float = Field(..., description="JSON structure similarity")
    overall_similarity: float = Field(..., description="Weighted overall similarity")
    
    # Detailed metrics
    text_metrics: Dict[str, Any] = Field(default_factory=dict)
    structural_metrics: Dict[str, Any] = Field(default_factory=dict)


class JSONDifference(BaseModel):
    """A single difference between JSON objects"""
    path: str = Field(..., description="JSON path to the difference")
    type: str = Field(..., description="Type of difference: added, removed, changed, type_change")
    value_1: Any = Field(None, description="Value in first JSON")
    value_2: Any = Field(None, description="Value in second JSON")


class CompareJSONResponse(BaseModel):
    """Response from JSON comparison"""
    metrics: JSONComparisonMetrics
    text_comparison: Dict[str, Any] = Field(default_factory=dict)
    structural_differences: List[JSONDifference] = Field(default_factory=list)
    summary: Dict[str, Any] = Field(default_factory=dict)
    comparison_time_seconds: float


@router.post(
    "/json",
    response_model=CompareJSONResponse,
    summary="Compare two JSON objects",
    description="""
    ## Compare Two JSON Objects
    
    Compare two page JSON objects (or any JSON structures) and return detailed similarity metrics.
    
    ### What This Does
    
    1. **Text Comparison**: Compares text content using multiple algorithms
    2. **Structural Comparison**: Analyzes JSON structure differences
    3. **Metadata Comparison**: Compares metadata fields
    4. **Visual Comparison**: Compares bounding boxes and font information
    
    ### Similarity Metrics
    
    - **Text Similarity** (Cosine): Semantic text similarity
    - **Jaccard Similarity**: Word overlap ratio
    - **Levenshtein Similarity**: Edit distance based similarity
    - **Structural Similarity**: JSON structure match percentage
    - **Overall Similarity**: Weighted average of all metrics
    
    ### Use Cases
    
    - Compare extracted page JSONs from different documents
    - Detect changes between document versions
    - Validate document transformations
    - Quality assurance for extraction pipelines
    
    ### Example Request
    
    ```json
    {
      "page_json_1": {
        "text": "Hello World",
        "text_blocks": [...],
        "metadata": {...}
      },
      "page_json_2": {
        "text": "Hello World!",
        "text_blocks": [...],
        "metadata": {...}
      }
    }
    ```
    
    ### Example Response
    
    ```json
    {
      "metrics": {
        "text_similarity": 0.95,
        "jaccard_similarity": 0.92,
        "levenshtein_similarity": 0.98,
        "structural_similarity": 0.88,
        "overall_similarity": 0.93
      },
      "text_comparison": {
        "char_diff": 1,
        "word_diff": 0,
        "line_diff": 0
      },
      "structural_differences": [
        {
          "path": "text",
          "type": "changed",
          "value_1": "Hello World",
          "value_2": "Hello World!"
        }
      ]
    }
    ```
    """,
    tags=["Comparison"]
)
async def compare_json_objects(request: CompareJSONRequest) -> CompareJSONResponse:
    """
    Compare two JSON objects and return detailed similarity metrics.
    
    This endpoint is useful for comparing extracted page JSONs or any structured data.
    """
    start_time = time.time()
    
    try:
        from api.services.json_comparison_service import JSONComparisonService
        
        # Initialize comparison service
        service = JSONComparisonService()
        
        # Perform comparison
        result = service.compare_json_objects(
            json1=request.page_json_1,
            json2=request.page_json_2,
            include_structural=request.include_structural_diff,
            include_text=request.include_text_diff
        )
        
        execution_time = time.time() - start_time
        
        logger.info(
            f"JSON comparison completed in {execution_time:.2f}s, "
            f"overall similarity: {result['metrics']['overall_similarity']:.2%}"
        )
        
        return CompareJSONResponse(
            metrics=JSONComparisonMetrics(**result['metrics']),
            text_comparison=result.get('text_comparison', {}),
            structural_differences=[
                JSONDifference(**diff) for diff in result.get('structural_differences', [])
            ],
            summary=result.get('summary', {}),
            comparison_time_seconds=execution_time
        )
        
    except Exception as e:
        logger.error(f"JSON comparison failed: {str(e)}", exc_info=True)
        raise ComparisonException(
            message="Failed to compare JSON objects",
            details={"error": str(e)}
        )

def _transform_comparison_result(
    engine_result,
    mode: str
) -> List[ComparisonResult]:
    """
    Transform DocumentComparator result to API response format.
    
    Args:
        engine_result: ComparisonResult from comparison_engine
        mode: Comparison mode used
    
    Returns:
        List of API ComparisonResult objects
    """
    api_results = []
    
    # Handle page comparisons
    if engine_result.page_comparison:
        for page_comp in engine_result.page_comparison:
            # Calculate document lengths from text_diff
            doc1_length = sum(
                seg.length for seg in page_comp.text_diff.segments 
                if seg.operation in ['equal', 'delete', 'replace']
            )
            doc2_length = sum(
                seg.length for seg in page_comp.text_diff.segments 
                if seg.operation in ['equal', 'insert', 'replace']
            )
            
            api_results.append(ComparisonResult(
                item_type="page",
                item_id=f"page_doc1_{page_comp.page_number_doc1}_doc2_{page_comp.page_number_doc2}",
                similarity=SimilarityScore(
                    structural=page_comp.similarity.structural,
                    content=page_comp.similarity.content,
                    lexical=page_comp.similarity.lexical,
                    semantic=page_comp.similarity.semantic,
                    embedding=page_comp.similarity.embedding or 0.0,
                    overall=page_comp.similarity.overall
                ),
                segments=_transform_text_diff(page_comp.text_diff),
                metadata={
                    "page_number_doc1": page_comp.page_number_doc1,
                    "page_number_doc2": page_comp.page_number_doc2,
                    "doc1_length": doc1_length,
                    "doc2_length": doc2_length,
                    "char_count_diff": page_comp.char_count_diff,
                    "word_count_diff": page_comp.word_count_diff,
                    "dimension_match": page_comp.dimension_match,
                    "edit_distance": page_comp.text_diff.edit_distance
                }
            ))
    
    # Handle section comparisons
    if engine_result.section_comparison:
        section_comp = engine_result.section_comparison
        
        # Use best match similarity if available
        if section_comp.best_match_similarity:
            similarity = SimilarityScore(
                structural=section_comp.best_match_similarity.structural,
                content=section_comp.best_match_similarity.content,
                lexical=section_comp.best_match_similarity.lexical,
                semantic=section_comp.best_match_similarity.semantic,
                embedding=section_comp.best_match_similarity.embedding or 0.0,
                overall=section_comp.best_match_similarity.overall
            )
        else:
            # No matches found - return zero similarity
            similarity = SimilarityScore(
                structural=0.0,
                content=0.0,
                lexical=0.0,
                semantic=0.0,
                embedding=0.0,
                overall=0.0
            )
        
        api_results.append(ComparisonResult(
            item_type="section",
            item_id=f"section_{section_comp.query}",
            similarity=similarity,
            segments=_transform_text_diff(section_comp.best_match_diff) if section_comp.best_match_diff else None,
            metadata={
                "query": section_comp.query,
                "doc1_matches": len(section_comp.matches_doc1),
                "doc2_matches": len(section_comp.matches_doc2),
                "paired_matches": len(section_comp.matched_pairs),
                "edit_distance": section_comp.best_match_diff.edit_distance if section_comp.best_match_diff else None,
                "matched_headings_doc1": [m.heading_doc1 for m in section_comp.matches_doc1] if section_comp.matches_doc1 else [],
                "matched_headings_doc2": [m.heading_doc2 for m in section_comp.matches_doc2] if section_comp.matches_doc2 else [],
                "segments_count": len(section_comp.best_match_diff.segments) if section_comp.best_match_diff else 0
            }
        ))
    
    # Handle table comparisons
    if engine_result.table_comparison:
        table_comp = engine_result.table_comparison
        
        # Calculate similarity based on structure
        if table_comp.structure_similarity is not None:
            similarity = SimilarityScore(
                structural=table_comp.structure_similarity,
                content=table_comp.structure_similarity,  # Use same for content
                lexical=table_comp.structure_similarity,
                semantic=table_comp.structure_similarity,
                embedding=table_comp.structure_similarity,
                overall=table_comp.structure_similarity
            )
        else:
            similarity = SimilarityScore(
                structural=0.0,
                content=0.0,
                lexical=0.0,
                semantic=0.0,
                embedding=0.0,
                overall=0.0
            )
        
        # Transform cell matches to include in metadata
        doc1_cells = [
            {
                "table_id": match.table_id,
                "row": match.row,
                "col": match.col,
                "cell_value": match.cell_value,
                "match_position": match.match_position
            }
            for match in table_comp.matches_doc1
        ]
        
        doc2_cells = [
            {
                "table_id": match.table_id,
                "row": match.row,
                "col": match.col,
                "cell_value": match.cell_value,
                "match_position": match.match_position
            }
            for match in table_comp.matches_doc2
        ]
        
        # Transform cell diffs to include details
        cell_diffs_list = []
        if table_comp.cell_diffs:
            for (row, col), diff in table_comp.cell_diffs.items():
                cell_diffs_list.append({
                    "position": {"row": row, "col": col},
                    "similarity": diff.similarity,
                    "edit_distance": diff.edit_distance,
                    "segments": [
                        {
                            "operation": seg.operation,
                            "text": seg.text,
                            "position": seg.position
                        }
                        for seg in diff.segments
                    ] if diff.segments else []
                })
        
        api_results.append(ComparisonResult(
            item_type="table",
            item_id=f"table_{table_comp.query}",
            similarity=similarity,
            segments=None,  # Tables don't have text diff segments at top level
            metadata={
                "query": table_comp.query,
                "doc1_matches": len(table_comp.matches_doc1),
                "doc2_matches": len(table_comp.matches_doc2),
                "structure_similarity": table_comp.structure_similarity,
                "row_count_diff": table_comp.row_count_diff,
                "col_count_diff": table_comp.col_count_diff,
                "cell_changes": len(table_comp.cell_diffs) if table_comp.cell_diffs else 0,
                "matching_cells_doc1": doc1_cells,
                "matching_cells_doc2": doc2_cells,
                "cell_diffs": cell_diffs_list
            }
        ))
    
    # Handle string comparisons
    if engine_result.string_comparison:
        string_comp = engine_result.string_comparison
        
        # Calculate average similarity from context similarities
        if string_comp.context_similarities:
            avg_sim = sum(s.overall for s in string_comp.context_similarities) / len(string_comp.context_similarities)
            # Use first context similarity for detailed metrics
            first_sim = string_comp.context_similarities[0]
            similarity = SimilarityScore(
                structural=first_sim.structural,
                content=first_sim.content,
                lexical=first_sim.lexical,
                semantic=first_sim.semantic,
                embedding=first_sim.embedding or 0.0,
                overall=avg_sim
            )
        else:
            similarity = SimilarityScore(
                structural=0.0,
                content=0.0,
                lexical=0.0,
                semantic=0.0,
                embedding=0.0,
                overall=0.0
            )
        
        # Transform occurrences to include in metadata
        doc1_occurrences = [
            {
                "position": occ.position,
                "page_number": occ.page_number,
                "context_before": occ.context_before,
                "matched_text": occ.matched_text,
                "context_after": occ.context_after
            }
            for occ in string_comp.occurrences_doc1
        ]
        
        doc2_occurrences = [
            {
                "position": occ.position,
                "page_number": occ.page_number,
                "context_before": occ.context_before,
                "matched_text": occ.matched_text,
                "context_after": occ.context_after
            }
            for occ in string_comp.occurrences_doc2
        ]
        
        # Transform context similarities
        context_similarities_list = [
            {
                "structural": sim.structural,
                "content": sim.content,
                "lexical": sim.lexical,
                "semantic": sim.semantic,
                "embedding": sim.embedding,
                "overall": sim.overall
            }
            for sim in string_comp.context_similarities
        ]
        
        api_results.append(ComparisonResult(
            item_type="string",
            item_id=f"string_{string_comp.query}",
            similarity=similarity,
            segments=None,  # String mode doesn't have diff segments at top level
            metadata={
                "query": string_comp.query,
                "doc1_occurrences": len(string_comp.occurrences_doc1),
                "doc2_occurrences": len(string_comp.occurrences_doc2),
                "avg_context_similarity": similarity.overall,
                "occurrences_doc1": doc1_occurrences,
                "occurrences_doc2": doc2_occurrences,
                "context_similarities": context_similarities_list
            }
        ))
    
    return api_results


def _transform_text_diff(text_diff) -> List[DiffSegment]:
    """
    Transform engine TextDiff to API DiffSegment format.
    
    Args:
        text_diff: TextDiff object from comparison engine
    
    Returns:
        List of DiffSegment objects for API response
    """
    if not text_diff or not text_diff.segments:
        return []
    
    api_segments = []
    for seg in text_diff.segments:
        # Map position tuple to dict format
        position = {
            "char_start": seg.position[0],
            "char_end": seg.position[1]
        }
        
        api_segments.append(DiffSegment(
            operation=seg.operation,
            text=seg.text,
            position=position,
            metadata=seg.metadata or {}
        ))
    
    return api_segments


# Batch Compare Endpoint
@router.post(
    "/batch",
    response_model=BatchComparisonResponse,
    summary="Batch compare multiple document pairs",
    description="""
    # Batch Compare Multiple Document Pairs
    
    Compare multiple document pairs in a single API request for efficient batch processing.
    
    ---
    
    ## Prerequisites
    
    1. ✅ All documents must be uploaded via `/documents/upload`
    2. ✅ All documents must be extracted via `/extraction/json` or `/extraction/summary`
    3. ✅ Maximum 100 comparison pairs per batch request
    
    ---
    
    ## Request Body
    
    **Required Fields:**
    - `comparisons` (array): Array of comparison request objects (max 100 items)
      - Each item follows the same structure as `/comparison/documents` request
      - Contains: `file_id_1`, `file_id_2`, `mode`, `query` (optional)
    
    ---
    
    ## Use Cases
    
    1. **Multi-Version Comparison**
       - Compare document version 1 vs 2, 2 vs 3, 3 vs 4
       - Track evolution across multiple versions
    
    2. **Cross-Document Analysis**
       - Compare multiple contracts against a template
       - Analyze variations across multiple sources
    
    3. **Parallel Processing**
       - Execute multiple comparisons in sequence
       - Get all results in single response
    
    ---
    
    ## Request Example
    
    ```json
    {
      "comparisons": [
        {
          "file_id_1": "doc1_v1",
          "file_id_2": "doc1_v2",
          "mode": "page"
        },
        {
          "file_id_1": "doc1_v2",
          "file_id_2": "doc1_v3",
          "mode": "page"
        },
        {
          "file_id_1": "contract_a",
          "file_id_2": "contract_template",
          "mode": "section",
          "query": "Terms and Conditions"
        },
        {
          "file_id_1": "report_q1",
          "file_id_2": "report_q2",
          "mode": "table",
          "query": "Total Revenue"
        }
      ]
    }
    ```
    
    ---
    
    ## Response Structure
    
    ```json
    {
      "total_comparisons": 4,
      "total_time_seconds": 8.45,
      "results": [
        {
          "file_id_1": "doc1_v1",
          "file_id_2": "doc1_v2",
          "mode": "page",
          "total_comparisons": 15,
          "results": [...],
          "comparison_time_seconds": 2.1
        },
        {
          "file_id_1": "doc1_v2",
          "file_id_2": "doc1_v3",
          "mode": "page",
          "total_comparisons": 15,
          "results": [...],
          "comparison_time_seconds": 2.3
        },
        {
          "file_id_1": "contract_a",
          "file_id_2": "contract_template",
          "mode": "section",
          "total_comparisons": 1,
          "results": [...],
          "comparison_time_seconds": 1.8
        },
        {
          "file_id_1": "report_q1",
          "file_id_2": "report_q2",
          "mode": "table",
          "total_comparisons": 1,
          "results": [...],
          "comparison_time_seconds": 2.25
        }
      ]
    }
    ```
    
    ---
    
    ## Response Fields
    
    **Top-Level Fields:**
    - `total_comparisons` (int): Total number of document pairs compared
    - `total_time_seconds` (float): Total execution time for entire batch
    - `results` (array): Array of individual comparison responses
      - Each item follows the same structure as `/comparison/documents` response
      - See `/comparison/documents` documentation for detailed response structure
    
    ---
    
    ## Performance Considerations
    
    - **Sequential Processing:** Comparisons are executed one after another (not parallel)
    - **Time Estimation:** ~2-5 seconds per page-mode comparison
    - **Memory Usage:** Scales linearly with number of comparisons
    - **Rate Limiting:** Maximum 100 comparison pairs per request
    
    ---
    
    ## Error Handling
    
    **Partial Success:** If one comparison fails, subsequent comparisons are NOT executed
    
    **400 Bad Request** - Invalid request format or exceeded limit
    ```json
    {
      "detail": "Maximum 100 comparison pairs allowed",
      "provided": 150
    }
    ```
    
    **404 Not Found** - Document not found (fails entire batch)
    ```json
    {
      "detail": "Document not found in batch comparison",
      "file_id": "invalid_id",
      "comparison_index": 2
    }
    ```
    
    **500 Internal Server Error** - Batch processing failed
    ```json
    {
      "detail": "Batch comparison failed",
      "total_pairs": 10,
      "error": "Error details"
    }
    ```
    
    ---
    
    ## Best Practices
    
    1. **Start Small:** Test with 2-3 comparisons before scaling up
    2. **Group by Mode:** Group similar comparison modes together for better resource utilization
    3. **Monitor Timing:** Check `total_time_seconds` to optimize batch size
    4. **Handle Errors:** Implement proper error handling for failed comparisons
    5. **Consider Pagination:** For very large batches, split into multiple requests
    """,
    status_code=status.HTTP_200_OK,
    tags=["Comparison"]
)
async def batch_compare(request: BatchComparisonRequest) -> BatchComparisonResponse:
    """
    Compare multiple document pairs in batch.
    
    Args:
        request: Batch comparison request with list of comparison pairs
    
    Returns:
        Results for all comparisons
    
    Raises:
        ComparisonException: If batch processing fails
    """
    batch_start = time.time()
    
    try:
        results = []
        
        for comparison_req in request.comparisons:
            result = await compare_documents(comparison_req)
            results.append(result)
        
        total_time = time.time() - batch_start
        
        logger.info(
            f"Batch comparison completed: {len(results)} comparisons "
            f"in {total_time:.2f}s"
        )
        
        return BatchComparisonResponse(
            total_comparisons=len(results),
            results=results,
            total_time_seconds=total_time
        )
        
    except Exception as e:
        logger.error(f"Batch comparison failed: {str(e)}", exc_info=True)
        raise ComparisonException(
            message="Batch comparison failed",
            details={"total_pairs": len(request.comparisons), "error": str(e)}
        )
