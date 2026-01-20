"""
Document Comparison Service Layer

Provides high-level comparison capabilities using the DocumentComparator engine.
Orchestrates comparisons between cached documents and formats results for API responses.

Responsibilities:
- Load cached JSON documents from database
- Execute comparisons using DocumentComparator
- Transform comparison results to API format
- Handle different comparison modes (page, section, table, string, all)
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from sqlalchemy.orm import Session

from api.db.models import ExtractedJSON
from api.exceptions import ComparisonException, FileNotFoundException
from doc_similarity.comparison_engine import DocumentComparator
from doc_similarity.comparison_schemas import ComparisonResult as EngineComparisonResult

logger = logging.getLogger(__name__)


class ComparisonService:
	"""
	Service for managing document comparison operations.
	
	Responsibilities:
	- Retrieve cached JSON documents
	- Execute comparisons using DocumentComparator
	- Transform engine results to API response format
	- Support all comparison modes
	"""
	
	def __init__(self, db_session: Session):
		"""Initialize comparison service with database session."""
		self.session = db_session
		self.comparator = DocumentComparator()
	
	def compare_documents(
		self,
		file_id_1: str,
		file_id_2: str,
		mode: str = "page",
		query: Optional[str] = None
	) -> Tuple[EngineComparisonResult, float]:
		"""
		Compare two documents using cached JSON.
		
		Args:
			file_id_1: First document file ID
			file_id_2: Second document file ID
			mode: Comparison mode (page, section, table, string, all)
			query: Query string for section/table/string modes
		
		Returns:
			Tuple of (ComparisonResult, execution_time)
		
		Raises:
			FileNotFoundException: If either document not found in cache
			ComparisonException: If comparison fails
		"""
		import time
		start_time = time.time()
		
		try:
			# Get cached JSON for both documents
			json1 = self._get_cached_json(file_id_1)
			json2 = self._get_cached_json(file_id_2)
			
			if not json1:
				raise FileNotFoundException(file_id_1)
			if not json2:
				raise FileNotFoundException(file_id_2)
			
			# Transform JSON to match comparison engine expectations
			json1 = self._transform_for_comparison(json1)
			json2 = self._transform_for_comparison(json2)
			
			# Write JSON to temporary files for DocumentComparator
			with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f1:
				json.dump(json1, f1)
				doc1_path = Path(f1.name)
			
			with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f2:
				json.dump(json2, f2)
				doc2_path = Path(f2.name)
			
			try:
				# Execute comparison
				result = self.comparator.compare(
					doc1_path=doc1_path,
					doc2_path=doc2_path,
					mode=mode,
					query=query
				)
				
				# Check if comparison succeeded
				if result.is_err():
					error = result.error
					raise ComparisonException(
						message=f"Comparison failed: {error.message}",
						details={"error": str(error)}
					)
				
				comparison_result = result.value
				execution_time = time.time() - start_time
				
				logger.info(
					f"Comparison completed: {file_id_1} vs {file_id_2} "
					f"(mode: {mode}) in {execution_time:.2f}s"
				)
				
				return comparison_result, execution_time
				
			finally:
				# Clean up temporary files
				try:
					doc1_path.unlink()
					doc2_path.unlink()
				except Exception as e:
					logger.warning(f"Failed to cleanup temp files: {e}")
		
		except FileNotFoundException:
			raise
		except ComparisonException:
			raise
		except Exception as e:
			logger.error(f"Comparison error: {str(e)}", exc_info=True)
			raise ComparisonException(
				message="Document comparison failed",
				details={"error": str(e)}
			)
	
	def _get_cached_json(self, file_id: str) -> Optional[Dict[str, Any]]:
		"""
		Retrieve cached JSON from database.
		
		Args:
			file_id: Document file ID
		
		Returns:
			Parsed JSON dict or None if not found
		"""
		try:
			record = self.session.query(ExtractedJSON).filter_by(file_id=file_id).first()
			
			if not record or not record.json_data:
				return None
			
			return json.loads(record.json_data)
			
		except Exception as e:
			logger.error(f"Error retrieving cached JSON for {file_id}: {e}")
			return None
	
	def _transform_for_comparison(self, json_data: Dict[str, Any]) -> Dict[str, Any]:
		"""
		Transform extracted JSON to match comparison engine expectations.
		
		Converts:
		- sections_index (hierarchical dict) → sections (hierarchical dict)
		- tables_index (list) → tables (list, but ensure compatibility)
		
		Args:
			json_data: Raw extracted JSON from database
		
		Returns:
			Transformed JSON compatible with comparison engine
		"""
		# Make a copy to avoid modifying original
		transformed = json_data.copy()
		
		# Transform sections_index to sections
		# sections_index is already a hierarchical dict from Section.to_dict()
		if 'sections_index' in json_data:
			sections_data = json_data['sections_index']
			
			# Check if it's the hierarchical structure or empty
			if sections_data and isinstance(sections_data, dict):
				# Already in correct format, just rename the key
				transformed['sections'] = sections_data
			elif sections_data and isinstance(sections_data, list):
				# If it's a list, take first item or create wrapper
				if len(sections_data) > 0 and isinstance(sections_data[0], dict):
					transformed['sections'] = sections_data[0]
				else:
					# Create empty root
					transformed['sections'] = {
						'heading': 'Document Root',
						'level': -1,
						'text_content': '',
						'children': sections_data if isinstance(sections_data, list) else [],
						'section_id': 'root',
						'page_range': [1, json_data.get('metadata', {}).get('total_pages', 1)]
					}
			else:
				# Empty or None - create empty root
				transformed['sections'] = {
					'heading': 'Document Root',
					'level': -1,
					'text_content': '',
					'children': [],
					'section_id': 'root',
					'page_range': [1, json_data.get('metadata', {}).get('total_pages', 1)]
				}
		else:
			# No sections_index - create empty root
			transformed['sections'] = {
				'heading': 'Document Root',
				'level': -1,
				'text_content': '',
				'children': [],
				'section_id': 'root',
				'page_range': [1, json_data.get('metadata', {}).get('total_pages', 1)]
			}
		
		# Ensure tables field exists (comparison engine looks for 'tables')
		# Also transform cells structure to data structure for table_comparator
		if 'tables_index' in json_data and 'tables' not in transformed:
			tables_list = json_data['tables_index']
			transformed_tables = []
			
			logger.info(f"Transforming {len(tables_list)} tables for comparison")
			
			for idx, table in enumerate(tables_list):
				# Create a copy of the table
				transformed_table = table.copy()
				
				# Transform 'cells' to 'data' format expected by table_comparator
				if 'cells' in table and table['cells']:
					# cells is a 2D array of Cell dicts: [[{text: "...", ...}, ...], ...]
					# We need to convert to simple 2D array of text values
					cells_2d = table['cells']
					data_2d = []
					
					# Check if cells_2d is actually a 2D array
					if isinstance(cells_2d, list) and len(cells_2d) > 0:
						for row_idx, row in enumerate(cells_2d):
							row_data = []
							if isinstance(row, list):
								for cell in row:
									# Extract just the text from each cell
									if isinstance(cell, dict):
										row_data.append(cell.get('text', ''))
									else:
										row_data.append(str(cell))
								data_2d.append(row_data)
							else:
								logger.warning(f"Table {idx}, row {row_idx} is not a list: {type(row)}")
						
						transformed_table['data'] = data_2d
						logger.info(f"Table {idx}: {len(data_2d)} rows x {len(data_2d[0]) if data_2d else 0} cols")
						if data_2d and len(data_2d) > 0:
							# Log first few cells for debugging
							first_row_sample = data_2d[0][:5] if len(data_2d[0]) > 5 else data_2d[0]
							logger.debug(f"Table {idx} first row sample: {first_row_sample}")
					else:
						logger.warning(f"Table {idx} cells is not a valid 2D array: {type(cells_2d)}")
						transformed_table['data'] = []
				else:
					# No cells field - table might be empty or in different format
					logger.warning(f"Table {idx} has no 'cells' field or cells is empty. Keys: {list(table.keys())}")
					transformed_table['data'] = []
				
				transformed_tables.append(transformed_table)
			
			transformed['tables'] = transformed_tables
			logger.info(f"Transformed {len(transformed_tables)} tables successfully")
		
		return transformed
