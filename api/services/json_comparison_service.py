"""
JSON Comparison Service

Provides comprehensive comparison capabilities for JSON objects.
Compares structure, content, and metadata with detailed metrics.
"""

import json
import logging
from typing import Dict, Any, List, Tuple
import numpy as np
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


class JSONComparisonService:
    """Service for comparing JSON objects with detailed metrics."""
    
    def __init__(self):
        """Initialize JSON comparison service."""
        pass
    
    def compare_json_objects(
        self,
        json1: Dict[str, Any],
        json2: Dict[str, Any],
        include_structural: bool = True,
        include_text: bool = True
    ) -> Dict[str, Any]:
        """
        Compare two JSON objects and return comprehensive metrics.
        
        Args:
            json1: First JSON object
            json2: Second JSON object
            include_structural: Include structural diff analysis
            include_text: Include text comparison
        
        Returns:
            Dictionary with metrics, differences, and summary
        """
        result = {
            'metrics': {},
            'text_comparison': {},
            'structural_differences': [],
            'summary': {}
        }
        
        # Text comparison (if both have text field)
        text1 = json1.get('text', '')
        text2 = json2.get('text', '')
        
        if include_text and (text1 or text2):
            text_metrics = self._compare_text(text1, text2)
            result['metrics'].update(text_metrics['metrics'])
            result['text_comparison'] = text_metrics['details']
        
        # Structural comparison
        if include_structural:
            structural_metrics = self._compare_structure(json1, json2)
            result['metrics']['structural_similarity'] = structural_metrics['similarity']
            result['metrics']['structural_metrics'] = structural_metrics['details']
            result['structural_differences'] = structural_metrics['differences']
        
        # Calculate overall similarity
        result['metrics']['overall_similarity'] = self._calculate_overall_similarity(
            result['metrics']
        )
        
        # Generate summary
        result['summary'] = self._generate_summary(json1, json2, result['metrics'])
        
        return result
    
    def _compare_text(self, text1: str, text2: str) -> Dict[str, Any]:
        """Compare text content using multiple algorithms."""
        
        # Cosine similarity (text_similarity)
        text_similarity = self._cosine_similarity(text1, text2)
        
        # Jaccard similarity (word overlap)
        jaccard_similarity = self._jaccard_similarity(text1, text2)
        
        # Levenshtein similarity (edit distance)
        levenshtein_similarity = self._levenshtein_similarity(text1, text2)
        
        # Calculate differences
        char_diff = abs(len(text1) - len(text2))
        words1 = text1.split()
        words2 = text2.split()
        word_diff = abs(len(words1) - len(words2))
        lines1 = text1.split('\n')
        lines2 = text2.split('\n')
        line_diff = abs(len(lines1) - len(lines2))
        
        return {
            'metrics': {
                'text_similarity': text_similarity,
                'jaccard_similarity': jaccard_similarity,
                'levenshtein_similarity': levenshtein_similarity,
                'text_metrics': {
                    'char_count_1': len(text1),
                    'char_count_2': len(text2),
                    'word_count_1': len(words1),
                    'word_count_2': len(words2),
                    'line_count_1': len(lines1),
                    'line_count_2': len(lines2)
                }
            },
            'details': {
                'char_diff': char_diff,
                'word_diff': word_diff,
                'line_diff': line_diff,
                'longer': 'json_1' if len(text1) > len(text2) else 'json_2' if len(text2) > len(text1) else 'equal'
            }
        }
    
    def _compare_structure(self, json1: Dict[str, Any], json2: Dict[str, Any]) -> Dict[str, Any]:
        """Compare JSON structure and find differences."""
        differences = []
        
        # Find differences recursively
        self._find_differences(json1, json2, '', differences)
        
        # Calculate structural similarity
        total_keys_1 = self._count_keys(json1)
        total_keys_2 = self._count_keys(json2)
        total_keys = max(total_keys_1, total_keys_2)
        
        if total_keys == 0:
            similarity = 1.0
        else:
            # Similarity based on number of differences
            similarity = max(0, 1 - (len(differences) / total_keys))
        
        return {
            'similarity': similarity,
            'differences': differences,
            'details': {
                'keys_in_json1': total_keys_1,
                'keys_in_json2': total_keys_2,
                'total_differences': len(differences),
                'added_keys': len([d for d in differences if d['type'] == 'added']),
                'removed_keys': len([d for d in differences if d['type'] == 'removed']),
                'changed_values': len([d for d in differences if d['type'] == 'changed']),
                'type_changes': len([d for d in differences if d['type'] == 'type_change'])
            }
        }
    
    def _find_differences(
        self,
        obj1: Any,
        obj2: Any,
        path: str,
        differences: List[Dict[str, Any]]
    ):
        """Recursively find differences between two objects."""
        
        # Handle None cases
        if obj1 is None and obj2 is None:
            return
        if obj1 is None:
            differences.append({
                'path': path or 'root',
                'type': 'added',
                'value_1': None,
                'value_2': self._serialize_value(obj2)
            })
            return
        if obj2 is None:
            differences.append({
                'path': path or 'root',
                'type': 'removed',
                'value_1': self._serialize_value(obj1),
                'value_2': None
            })
            return
        
        # Type change
        if type(obj1) != type(obj2):
            differences.append({
                'path': path or 'root',
                'type': 'type_change',
                'value_1': self._serialize_value(obj1),
                'value_2': self._serialize_value(obj2)
            })
            return
        
        # Compare dictionaries
        if isinstance(obj1, dict):
            all_keys = set(obj1.keys()) | set(obj2.keys())
            for key in all_keys:
                new_path = f"{path}.{key}" if path else key
                
                if key not in obj1:
                    differences.append({
                        'path': new_path,
                        'type': 'added',
                        'value_1': None,
                        'value_2': self._serialize_value(obj2[key])
                    })
                elif key not in obj2:
                    differences.append({
                        'path': new_path,
                        'type': 'removed',
                        'value_1': self._serialize_value(obj1[key]),
                        'value_2': None
                    })
                else:
                    self._find_differences(obj1[key], obj2[key], new_path, differences)
        
        # Compare lists
        elif isinstance(obj1, list):
            max_len = max(len(obj1), len(obj2))
            for i in range(max_len):
                new_path = f"{path}[{i}]"
                
                if i >= len(obj1):
                    differences.append({
                        'path': new_path,
                        'type': 'added',
                        'value_1': None,
                        'value_2': self._serialize_value(obj2[i])
                    })
                elif i >= len(obj2):
                    differences.append({
                        'path': new_path,
                        'type': 'removed',
                        'value_1': self._serialize_value(obj1[i]),
                        'value_2': None
                    })
                else:
                    self._find_differences(obj1[i], obj2[i], new_path, differences)
        
        # Compare primitives
        else:
            if obj1 != obj2:
                differences.append({
                    'path': path or 'root',
                    'type': 'changed',
                    'value_1': self._serialize_value(obj1),
                    'value_2': self._serialize_value(obj2)
                })
    
    def _serialize_value(self, value: Any) -> Any:
        """Serialize value for JSON response (truncate long values)."""
        if isinstance(value, (dict, list)):
            # Truncate long structures
            str_val = str(value)
            if len(str_val) > 100:
                return str_val[:100] + '...'
            return value
        elif isinstance(value, str) and len(value) > 200:
            return value[:200] + '...'
        return value
    
    def _count_keys(self, obj: Any) -> int:
        """Count total number of keys in nested structure."""
        if isinstance(obj, dict):
            count = len(obj)
            for value in obj.values():
                count += self._count_keys(value)
            return count
        elif isinstance(obj, list):
            count = 0
            for item in obj:
                count += self._count_keys(item)
            return count
        return 0
    
    def _cosine_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        if not text1 or not text2:
            return 0.0 if text1 != text2 else 1.0
        
        # Simple word-based cosine similarity
        words1 = text1.lower().split()
        words2 = text2.lower().split()
        
        if not words1 or not words2:
            return 0.0 if words1 != words2 else 1.0
        
        # Create word frequency vectors
        all_words = set(words1) | set(words2)
        vec1 = np.array([words1.count(word) for word in all_words])
        vec2 = np.array([words2.count(word) for word in all_words])
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity (word overlap)."""
        if not text1 and not text2:
            return 1.0
        if not text1 or not text2:
            return 0.0
        
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        if not union:
            return 0.0
        
        return len(intersection) / len(union)
    
    def _levenshtein_similarity(self, text1: str, text2: str) -> float:
        """Calculate normalized Levenshtein similarity."""
        if text1 == text2:
            return 1.0
        if not text1 or not text2:
            return 0.0
        
        # Use SequenceMatcher for efficiency
        matcher = SequenceMatcher(None, text1, text2)
        return matcher.ratio()
    
    def _calculate_overall_similarity(self, metrics: Dict[str, Any]) -> float:
        """Calculate weighted overall similarity."""
        weights = {
            'text_similarity': 0.4,
            'jaccard_similarity': 0.2,
            'levenshtein_similarity': 0.2,
            'structural_similarity': 0.2
        }
        
        total_weight = 0
        weighted_sum = 0
        
        for metric, weight in weights.items():
            if metric in metrics:
                weighted_sum += metrics[metric] * weight
                total_weight += weight
        
        if total_weight == 0:
            return 0.0
        
        return weighted_sum / total_weight
    
    def _generate_summary(
        self,
        json1: Dict[str, Any],
        json2: Dict[str, Any],
        metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate human-readable summary of comparison."""
        
        overall = metrics.get('overall_similarity', 0)
        
        if overall >= 0.95:
            verdict = "Nearly Identical"
        elif overall >= 0.80:
            verdict = "Very Similar"
        elif overall >= 0.60:
            verdict = "Moderately Similar"
        elif overall >= 0.40:
            verdict = "Somewhat Different"
        else:
            verdict = "Very Different"
        
        summary = {
            'verdict': verdict,
            'overall_similarity_percent': round(overall * 100, 2),
            'text_similarity_percent': round(metrics.get('text_similarity', 0) * 100, 2),
            'structural_similarity_percent': round(metrics.get('structural_similarity', 0) * 100, 2),
        }
        
        # Add metadata comparison
        if 'metadata' in json1 and 'metadata' in json2:
            meta1 = json1['metadata']
            meta2 = json2['metadata']
            summary['metadata_comparison'] = {
                'page_number_match': meta1.get('page_number') == meta2.get('page_number'),
                'dimensions_match': meta1.get('dimensions') == meta2.get('dimensions'),
                'char_count_diff': abs(
                    meta1.get('char_count', 0) - meta2.get('char_count', 0)
                ),
                'word_count_diff': abs(
                    meta1.get('word_count', 0) - meta2.get('word_count', 0)
                ),
                'image_count_diff': abs(
                    meta1.get('image_count', 0) - meta2.get('image_count', 0)
                )
            }
        
        # Add text blocks comparison
        if 'text_blocks' in json1 and 'text_blocks' in json2:
            blocks1 = json1.get('text_blocks', [])
            blocks2 = json2.get('text_blocks', [])
            summary['text_blocks_comparison'] = {
                'count_json1': len(blocks1),
                'count_json2': len(blocks2),
                'count_diff': abs(len(blocks1) - len(blocks2))
            }
        
        # Add images comparison
        if 'images' in json1 and 'images' in json2:
            images1 = json1.get('images', [])
            images2 = json2.get('images', [])
            summary['images_comparison'] = {
                'count_json1': len(images1),
                'count_json2': len(images2),
                'count_diff': abs(len(images1) - len(images2))
            }
        
        return summary
