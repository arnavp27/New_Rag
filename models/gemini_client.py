"""
Production-ready Gemini client for filter extraction and response generation
Includes retry logic, error handling, and async support
"""

import os
import json
import logging
import asyncio
from typing import Dict, List, Any, Optional, Union
import time
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings


class GeminiClient:
    """
    Production-ready Gemini client with comprehensive error handling
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Configure Gemini
        genai.configure(api_key=self.settings.google_api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel(
            model_name=self.settings.models.gemini_model,
            safety_settings={
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            }
        )
        
        # Generation config
        self.generation_config = genai.GenerationConfig(
            temperature=self.settings.models.gemini_temperature,
            max_output_tokens=self.settings.models.gemini_max_tokens,
            top_p=0.95,
            top_k=40
        )
        
        self.logger.info(f"Initialized Gemini client with model: {self.settings.models.gemini_model}")
    
    def generate_content(
        self, 
        prompt: str, 
        max_retries: int = 3,
        custom_config: Optional[Dict] = None
    ) -> Optional[str]:
        """
        Generate content with retry logic and error handling
        
        Args:
            prompt: Input prompt
            max_retries: Maximum retry attempts
            custom_config: Override generation config
            
        Returns:
            Generated text or None if failed
        """
        config = self.generation_config
        if custom_config:
            config = genai.GenerationConfig(**custom_config)
        
        for attempt in range(max_retries):
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=config
                )
                
                if response.text:
                    return response.text.strip()
                else:
                    self.logger.warning(f"Empty response on attempt {attempt + 1}")
                    
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_retries - 1:
                    self.logger.error("All retry attempts failed")
                    return None
                    
                # Wait before retry (exponential backoff)
                await_time = 2 ** attempt
                self.logger.info(f"Retrying in {await_time} seconds...")
                time.sleep(await_time)
        
        return None
    
    def extract_json_from_response(self, response_text: str) -> Dict[str, Any]:
        """
        Extract JSON from Gemini response, handling various formats
        
        Args:
            response_text: Raw response from Gemini
            
        Returns:
            Parsed JSON dictionary
        """
        if not response_text:
            return {}
        
        # Clean response text
        text = response_text.strip()
        
        # Handle markdown code blocks
        if "```json" in text:
            try:
                json_part = text.split("```json")[1].split("```")[0].strip()
                return json.loads(json_part)
            except (IndexError, json.JSONDecodeError) as e:
                self.logger.warning(f"Failed to parse JSON from markdown: {e}")
        
        # Handle regular code blocks
        if text.startswith("```") and text.endswith("```"):
            try:
                json_part = text[3:-3].strip()
                return json.loads(json_part)
            except json.JSONDecodeError as e:
                self.logger.warning(f"Failed to parse JSON from code block: {e}")
        
        # Try to parse as direct JSON
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Last resort: try to find JSON in text
            import re
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError as e:
                    self.logger.error(f"Failed to parse extracted JSON: {e}")
        
        self.logger.error(f"Could not extract JSON from response: {text[:200]}...")
        return {}


class FilterExtractor:
    """
    Specialized filter extraction using Gemini
    """
    
    def __init__(self, gemini_client: GeminiClient):
        self.client = gemini_client
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
    
    def extract_filters(
        self, 
        query: str, 
        current_filters: Dict[str, Any],
        conversation_context: str = ""
    ) -> Dict[str, Any]:
        """
        Extract and validate filters from user query
        """
        prompt = self._build_filter_prompt(query, current_filters, conversation_context)
        
        response = self.client.generate_content(
            prompt,
            custom_config={
                "temperature": 0.1,  # Low temperature for consistency
                "max_output_tokens": 1024
            }
        )
        
        if not response:
            self.logger.error("No response from Gemini for filter extraction")
            return {}
        
        # Extract and validate JSON
        filters = self.client.extract_json_from_response(response)
        validated_filters = self._validate_filters(filters)
        
        self.logger.info(
            f"Filter extraction - Query: '{query[:50]}...' "
            f"Raw: {filters} Validated: {validated_filters}"
        )
        
        return validated_filters
    
    def _build_filter_prompt(
        self, 
        query: str, 
        current_filters: Dict[str, Any],
        conversation_context: str
    ) -> str:
        """Build the filter extraction prompt"""
        
        schema = self.settings.get_filter_validation_schema()
        
        return f"""You are an expert filter extraction system for a political statement database.

TASK: Extract filters from the user's query and intelligently handle conflicts with existing filters.

## AVAILABLE FILTERS:
- sentiment: {schema['sentiment']}
- theme: {schema['theme']}
- classification: {schema['classification']}
- temporal_focus: {schema['temporal_focus']}
- content_type: {schema['content_type']}
- perspective: {schema['perspective']}
- politician: (any politician name)
- source: (news source name)
- publish_date: (year format like "2024")

## CURRENT ACTIVE FILTERS:
{json.dumps(current_filters, indent=2) if current_filters else "No active filters"}

## RECENT CONVERSATION:
{conversation_context or "No previous context"}

## INTELLIGENT CONFLICT RESOLUTION:

1. **REPLACEMENT SIGNALS**: "instead", "change to", "not", "rather than", "switch to"
   → Replace the conflicting filter completely

2. **ADDITIVE SIGNALS**: "also", "and", "plus", "additionally", "too", "as well", "include"
   → Add to existing values (for list-type filters)

3. **RESET SIGNALS**: {schema['reset_phrases']}
   → Return {{"reset": true}} and any new filters

4. **DEFAULT BEHAVIOR**: Same field → replace, new field → add

## COMPREHENSIVE EXAMPLES:

**Example 1 - Basic Filter**
Query: "Show me positive statements about politics"
Current: {{}}
Output: {{"sentiment": "Positive", "theme": ["Politics"]}}

**Example 2 - Additive (Key Pattern!)**
Query: "What about economy too?" OR "Also show economy related ones"
Current: {{"sentiment": "Positive", "theme": ["Politics"]}}
Output: {{"theme": ["Politics", "Economy & Finance"]}}

**Example 3 - Replacement (Key Pattern!)**
Query: "Change to negative sentiment instead" OR "Show negative ones rather than positive"
Current: {{"sentiment": "Positive", "theme": ["Politics"]}}
Output: {{"sentiment": "Negative"}}

**Example 4 - Reset**
Query: "Start over and show me rhetorical statements"
Current: {{"sentiment": "Positive", "theme": ["Politics"]}}
Output: {{"reset": true, "classification": "Rhetoric"}}

**Example 5 - Complex Multi-filter**
Query: "Find statements by the politician about economy with negative sentiment"
Current: {{}}
Output: {{"perspective": "By Politician", "theme": ["Economy & Finance"], "sentiment": "Negative"}}

**Example 6 - Perspective Change**
Query: "What did the politician himself say?" 
Current: {{"sentiment": "Positive", "perspective": "About Politician"}}
Output: {{"perspective": "By Politician"}}

**Example 7 - No Filters Detected**
Query: "What is the overall situation?"
Current: {{"sentiment": "Positive"}}
Output: {{}}

**Example 8 - Temporal Context**
Query: "Show me recent statements"
Current: {{}}
Output: {{"temporal_focus": "Contemporaneous"}}

**Example 9 - Multiple Themes Addition**
Query: "Include social welfare and infrastructure too"
Current: {{"theme": ["Politics"]}}
Output: {{"theme": ["Politics", "Health & Social Welfare", "Infrastructure & Development"]}}

**Example 10 - Filter Removal Intent**
Query: "Remove the economy filter but keep everything else"
Current: {{"sentiment": "Positive", "theme": ["Politics", "Economy & Finance"]}}
Output: {{"theme": ["Politics"]}}

## USER QUERY: "{query}"

CRITICAL INSTRUCTIONS:
- Return ONLY valid JSON
- For additive operations on themes, return the COMPLETE array including existing values
- Pay attention to language cues for replacement vs addition
- If unsure about intent, favor addition over replacement
- Always validate against the available options

JSON Response:"""
    
    def _validate_filters(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Validate extracted filters against schema"""
        if not filters:
            return {}
        
        validated = {}
        schema = self.settings.get_filter_validation_schema()
        
        # Handle special cases
        if "reset" in filters:
            validated["reset"] = bool(filters["reset"])
        
        # Handle string fields
        for field in ["politician", "source", "publish_date"]:
            if field in filters and filters[field]:
                validated[field] = str(filters[field])
        
        # Handle schema-validated fields
        for field, valid_options in schema.items():
            if field == "reset_phrases":
                continue
                
            if field in filters:
                value = filters[field]
                
                if isinstance(value, list):
                    # Validate array values
                    validated_list = []
                    for item in value:
                        if item in valid_options:
                            validated_list.append(item)
                        else:
                            self.logger.warning(f"Invalid {field} value: {item}")
                    
                    if validated_list:
                        validated[field] = validated_list
                        
                elif value in valid_options:
                    validated[field] = value
                else:
                    self.logger.warning(f"Invalid {field} value: {value}")
        
        return validated


class ResponseGenerator:
    """
    DEPRECATED: Response generation moved to OllamaResponseGenerator
    Kept for backward compatibility and potential fallback
    """
    
    def __init__(self, gemini_client: GeminiClient):
        self.client = gemini_client
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        self.logger.warning("Using deprecated Gemini ResponseGenerator. Consider switching to OllamaResponseGenerator")
        
    def generate_response(
        self,
        query: str,
        retrieved_statements: List[Dict[str, Any]],
        active_filters: Dict[str, Any],
        conversation_history: str = ""
    ) -> Dict[str, Any]:
        """
        Generate comprehensive response with citations
        """
        prompt = self._build_response_prompt(
            query, retrieved_statements, active_filters, conversation_history
        )
        
        response = self.client.generate_content(
            prompt,
            custom_config={
                "temperature": 0.3,  # Slightly higher for more natural responses
                "max_output_tokens": 2048
            }
        )
        
        if not response:
            return {
                "response": "I apologize, but I'm unable to generate a response at the moment. Please try again.",
                "sources_used": [],
                "confidence": "low"
            }
        
        return self._parse_response(response, retrieved_statements)
    
    def _build_response_prompt(
        self,
        query: str,
        statements: List[Dict[str, Any]],
        filters: Dict[str, Any],
        conversation_history: str
    ) -> str:
        """Build response generation prompt"""
        
        # Format statements for context
        context_statements = []
        for i, stmt in enumerate(statements[:10], 1):  # Limit to top 10
            context_statements.append(
                f"[{i}] Statement: {stmt.get('statement', '')}\n"
                f"    Summary: {stmt.get('summary', '')}\n"
                f"    Source: {stmt.get('source', '')} - {stmt.get('title', '')}\n"
                f"    Metadata: Sentiment={stmt.get('sentiment', '')}, Theme={stmt.get('theme', [])}\n"
            )
        
        active_filters_text = json.dumps(filters, indent=2) if filters else "No active filters"
        
        return f"""You are an expert political analyst providing comprehensive answers about political statements and actions.

## USER QUERY: "{query}"

## ACTIVE SEARCH FILTERS:
{active_filters_text}

## RETRIEVED STATEMENTS (Most Relevant):
{chr(10).join(context_statements)}

## RECENT CONVERSATION CONTEXT:
{conversation_history or "No previous context"}

## INSTRUCTIONS:
1. Provide a comprehensive, well-structured answer to the user's query
2. Base your response primarily on the retrieved statements
3. Use specific examples and quotes when relevant
4. Include source citations using [1], [2], etc. format
5. If filters are active, acknowledge what subset of data you're analyzing
6. Maintain objectivity while being informative
7. If the retrieved statements don't fully answer the query, acknowledge limitations

## RESPONSE FORMAT:
Provide a natural, flowing response that incorporates the relevant information with proper citations.

Response:"""
    
    def _parse_response(
        self, 
        response: str, 
        statements: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Parse and structure the generated response"""
        
        # Extract citation numbers from response
        import re
        citations = re.findall(r'\[(\d+)\]', response)
        
        sources_used = []
        for cite_num in set(citations):
            try:
                idx = int(cite_num) - 1
                if 0 <= idx < len(statements):
                    sources_used.append({
                        "statement": statements[idx].get("statement", ""),
                        "source": statements[idx].get("source", ""),
                        "title": statements[idx].get("title", ""),
                        "url": statements[idx].get("url", ""),
                        "citation_number": cite_num
                    })
            except (ValueError, IndexError):
                continue
        
        return {
            "response": response,
            "sources_used": sources_used,
            "confidence": "high" if len(sources_used) > 0 else "medium"
        }


if __name__ == "__main__":
    # Test the Gemini client
    try:
        client = GeminiClient()
        extractor = FilterExtractor(client)
        
        # Test filter extraction
        test_queries = [
            "Show me positive statements about politics",
            "What about economy too?",
            "Change to negative instead",
            "Start fresh - show me all rhetorical statements"
        ]
        
        current_filters = {}
        for query in test_queries:
            print(f"\nQuery: {query}")
            filters = extractor.extract_filters(query, current_filters)
            print(f"Extracted filters: {filters}")
            
            # Update current filters (simplified)
            if filters.get("reset"):
                current_filters = {k: v for k, v in filters.items() if k != "reset"}
            else:
                current_filters.update(filters)
            print(f"Active filters: {current_filters}")
        
    except Exception as e:
        print(f"Error testing Gemini client: {e}")
