"""
Smart Filter Management System with LLM-powered conflict resolution
Handles conversation history, filter extraction, and dynamic updates
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from config.settings import get_settings


@dataclass
class ConversationTurn:
    """Represents a single conversation turn"""
    query: str
    detected_filters: Dict[str, Any]
    active_filters_after: Dict[str, Any]
    timestamp: datetime
    reset_triggered: bool = False


class FilterManager:
    """
    Production-ready filter management with LLM-powered conflict resolution
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.conversation_history: List[ConversationTurn] = []
        self.active_filters: Dict[str, Any] = {}
        self.logger = logging.getLogger(__name__)
        
    def update_filters(
        self, 
        query: str, 
        detected_filters: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Update active filters based on new query and detected filters
        
        Args:
            query: User's current query
            detected_filters: Filters detected by LLM from current query
            
        Returns:
            Tuple of (updated_filters, reset_triggered)
        """
        reset_triggered = self._check_reset_triggers(query, detected_filters)
        
        if reset_triggered:
            self.active_filters = {}
            self.logger.info("Filters reset due to reset trigger")
        
        # Store conversation turn
        turn = ConversationTurn(
            query=query,
            detected_filters=detected_filters,
            active_filters_after=self.active_filters.copy(),
            timestamp=datetime.now(),
            reset_triggered=reset_triggered
        )
        
        # Update active filters if not reset
        if not reset_triggered and detected_filters:
            self.active_filters.update(detected_filters)
        
        # Update turn with final filters
        turn.active_filters_after = self.active_filters.copy()
        self.conversation_history.append(turn)
        
        self.logger.info(
            f"Updated filters - Query: '{query[:50]}...' "
            f"Active filters: {self.active_filters}"
        )
        
        return self.active_filters.copy(), reset_triggered
    
    def _check_reset_triggers(
        self, 
        query: str, 
        detected_filters: Dict[str, Any]
    ) -> bool:
        """Check if query contains reset triggers"""
        query_lower = query.lower()
        reset_phrases = self.settings.filters.RESET_PHRASES
        
        # Check for explicit reset phrases
        for phrase in reset_phrases:
            if phrase in query_lower:
                return True
        
        # Check for reset in detected filters
        return detected_filters.get("reset", False)
    
    def get_conversation_context(self, last_n_turns: int = 3) -> str:
        """
        Get formatted conversation context for LLM prompts
        
        Args:
            last_n_turns: Number of recent turns to include
            
        Returns:
            Formatted conversation context
        """
        if not self.conversation_history:
            return "No previous conversation history."
        
        recent_turns = self.conversation_history[-last_n_turns:]
        
        context_parts = []
        for i, turn in enumerate(recent_turns, 1):
            context_parts.append(
                f"Turn {i}: User asked: '{turn.query}'\n"
                f"Detected filters: {turn.detected_filters}\n"
                f"Active filters after: {turn.active_filters_after}"
            )
        
        return "\n\n".join(context_parts)
    
    def get_active_filters_summary(self) -> str:
        """Get human-readable summary of active filters"""
        if not self.active_filters:
            return "No active filters - searching all statements"
        
        summary_parts = []
        for key, value in self.active_filters.items():
            if isinstance(value, list):
                summary_parts.append(f"{key}: {', '.join(value)}")
            else:
                summary_parts.append(f"{key}: {value}")
        
        return "Active filters: " + " | ".join(summary_parts)
    
    def clear_history(self):
        """Clear conversation history and filters"""
        self.conversation_history = []
        self.active_filters = {}
        self.logger.info("Cleared conversation history and filters")
    
    def to_dict(self) -> Dict[str, Any]:
        """Export conversation state to dictionary"""
        return {
            "active_filters": self.active_filters,
            "conversation_history": [
                {
                    **asdict(turn),
                    "timestamp": turn.timestamp.isoformat()
                }
                for turn in self.conversation_history
            ]
        }
    
    def from_dict(self, data: Dict[str, Any]):
        """Import conversation state from dictionary"""
        self.active_filters = data.get("active_filters", {})
        
        history_data = data.get("conversation_history", [])
        self.conversation_history = []
        
        for turn_data in history_data:
            turn_data["timestamp"] = datetime.fromisoformat(turn_data["timestamp"])
            self.conversation_history.append(ConversationTurn(**turn_data))


class GeminiFilterExtractor:
    """
    LLM-powered filter extraction and conflict resolution using Gemini
    """
    
    def __init__(self, gemini_client):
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
        Extract filters from query using Gemini with context awareness
        
        Args:
            query: User's current query
            current_filters: Currently active filters
            conversation_context: Previous conversation turns
            
        Returns:
            Dictionary of extracted/updated filters
        """
        prompt = self._build_filter_extraction_prompt(
            query, current_filters, conversation_context
        )
        
        try:
            response = self.client.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.1,
                    "max_output_tokens": 1024
                }
            )
            
            # Parse JSON response
            response_text = response.text.strip()
            if response_text.startswith("```json"):
                response_text = response_text.split("```json")[1].split("```")[0]
            elif response_text.startswith("```"):
                response_text = response_text.split("```")[1]
            
            filters = json.loads(response_text)
            
            self.logger.info(f"Extracted filters: {filters}")
            return filters
            
        except Exception as e:
            self.logger.error(f"Filter extraction failed: {e}")
            return {}
    
    def _build_filter_extraction_prompt(
        self, 
        query: str, 
        current_filters: Dict[str, Any],
        conversation_context: str
    ) -> str:
        """Build comprehensive prompt for filter extraction"""
        
        schema = self.settings.get_filter_validation_schema()
        
        return f"""
You are an advanced filter extraction system for a political statement database. Your job is to:

1. Extract filters from the user's query
2. Handle conflicts with existing filters intelligently 
3. Detect reset triggers
4. Maintain conversation continuity

## AVAILABLE FILTER FIELDS:
- sentiment: {schema['sentiment']}
- theme: {schema['theme']}
- classification: {schema['classification']}
- temporal_focus: {schema['temporal_focus']}
- content_type: {schema['content_type']}
- perspective: {schema['perspective']}
- politician: (any politician name)
- source: (news source name)
- publish_date: (year like "2024")

## CURRENT ACTIVE FILTERS:
{current_filters or "None"}

## CONVERSATION CONTEXT:
{conversation_context or "No previous context"}

## CONFLICT RESOLUTION RULES:
1. **Replacement Intent**: Words like "instead", "change to", "not", "rather than" → Replace existing filter
2. **Additive Intent**: Words like "also", "and", "plus", "additionally", "too" → Add to existing filter
3. **Reset Intent**: Phrases like "start over", "reset", "clear filters", "show everything" → Set "reset": true
4. **Default**: For same field → replace, for new field → add

## EXAMPLES:

### Example 1 - Direct Filter
Query: "Show me positive statements about politics"
Current Filters: {{}}
Response: {{"sentiment": "Positive", "theme": ["Politics"]}}

### Example 2 - Additive
Query: "What about economy too?"  
Current Filters: {{"sentiment": "Positive", "theme": ["Politics"]}}
Response: {{"theme": ["Politics", "Economy & Finance"]}}

### Example 3 - Replacement
Query: "Change to negative sentiment instead"
Current Filters: {{"sentiment": "Positive", "theme": ["Politics"]}}  
Response: {{"sentiment": "Negative"}}

### Example 4 - Reset Trigger
Query: "Start fresh - show me all rhetorical statements"
Current Filters: {{"sentiment": "Positive", "theme": ["Politics"]}}
Response: {{"reset": true, "classification": "Rhetoric"}}

### Example 5 - Complex Query
Query: "Find negative statements by the politician about economy from recent times"
Current Filters: {{}}
Response: {{"sentiment": "Negative", "perspective": "By Politician", "theme": ["Economy & Finance"], "temporal_focus": "Contemporaneous"}}

### Example 6 - No Filters
Query: "What is the politician's view on development?"
Current Filters: {{}}
Response: {{}}

### Example 7 - Removing Filters
Query: "Remove economy filter but keep positive sentiment"
Current Filters: {{"sentiment": "Positive", "theme": ["Politics", "Economy & Finance"]}}
Response: {{"theme": ["Politics"]}}

## USER QUERY: "{query}"

Return ONLY a JSON object with the filters to update. If no filters detected, return {{}}.
For additive operations, return the COMPLETE list including existing values.
For reset operations, include "reset": true.

JSON Response:
"""
    
    def validate_filters(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Validate extracted filters against schema"""
        if not filters:
            return {}
            
        validated = {}
        schema = self.settings.get_filter_validation_schema()
        
        for key, value in filters.items():
            if key == "reset":
                validated[key] = bool(value)
                continue
                
            if key == "politician" or key == "source" or key == "publish_date":
                validated[key] = str(value)
                continue
            
            if key in schema:
                if isinstance(value, list):
                    # Validate list values
                    validated_list = []
                    for item in value:
                        if item in schema[key]:
                            validated_list.append(item)
                        else:
                            self.logger.warning(f"Invalid {key} value: {item}")
                    if validated_list:
                        validated[key] = validated_list
                else:
                    # Validate single value
                    if value in schema[key]:
                        validated[key] = value
                    else:
                        self.logger.warning(f"Invalid {key} value: {value}")
            else:
                self.logger.warning(f"Unknown filter field: {key}")
        
        return validated


if __name__ == "__main__":
    # Test the filter manager
    import google.generativeai as genai
    
    # Mock Gemini client for testing
    class MockGeminiClient:
        def generate_content(self, prompt, generation_config=None):
            class MockResponse:
                text = '{"sentiment": "Positive", "theme": ["Politics"]}'
            return MockResponse()
    
    # Test filter manager
    manager = FilterManager()
    extractor = GeminiFilterExtractor(MockGeminiClient())
    
    # Test sequence
    queries = [
        "Show me positive statements",
        "What about economy too?", 
        "Change to negative instead",
        "Start over - show me everything"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        
        # Extract filters
        context = manager.get_conversation_context()
        detected = extractor.extract_filters(query, manager.active_filters, context)
        
        # Update manager
        active, reset = manager.update_filters(query, detected)
        
        print(f"Active filters: {active}")
        print(f"Summary: {manager.get_active_filters_summary()}")
