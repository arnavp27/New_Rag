"""
Ollama-based Response Generation using Gemma 2B
"""

import logging
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings

try:
    from langchain_community.llms import Ollama
    from langchain.prompts import PromptTemplate
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logging.warning("LangChain not available, falling back to direct Ollama client")

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class OllamaResponseGenerator:
    """
    Response generation using Ollama with Gemma 2B
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        if not LANGCHAIN_AVAILABLE and not OLLAMA_AVAILABLE:
            raise RuntimeError("Neither langchain nor ollama package available")
        
        # Ollama configuration
        self.model_name = self.settings.models.ollama_generation_model
        self.temperature = self.settings.models.ollama_generation_temperature
        self.max_tokens = self.settings.models.ollama_generation_max_tokens
        
        # Initialize client
        self.client = None
        self.ollama_client = None
        
        self.logger.info(f"Initializing Ollama generator with {self.model_name}")
    
    def initialize(self) -> bool:
        """Initialize Ollama client"""
        try:
            if LANGCHAIN_AVAILABLE:
                # Use LangChain wrapper (preferred)
                self.client = Ollama(
                    model=self.model_name,
                    temperature=self.temperature,
                    base_url=f"http://{self.settings.models.ollama_host}:{self.settings.models.ollama_port}"
                )
                # Test the connection
                test_response = self.client("Hello")
                self.logger.info("LangChain Ollama client initialized successfully")
                
            else:
                # Use direct Ollama client
                self.ollama_client = ollama.Client(
                    host=f"http://{self.settings.models.ollama_host}:{self.settings.models.ollama_port}"
                )
                # Test the connection
                test_response = self.ollama_client.generate(
                    model=self.model_name,
                    prompt="Hello",
                    options={"temperature": self.temperature}
                )
                self.logger.info("Direct Ollama client initialized successfully")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Ollama client: {e}")
            return False
    
    def generate_response(
        self,
        query: str,
        retrieved_statements: List[Dict[str, Any]],
        active_filters: Dict[str, Any],
        conversation_history: str = ""
    ) -> Dict[str, Any]:
        """
        Generate comprehensive response using Ollama
        
        Args:
            query: User query
            retrieved_statements: Retrieved context statements
            active_filters: Active search filters
            conversation_history: Previous conversation context
            
        Returns:
            Response dictionary with generated text and metadata
        """
        try:
            # Build the prompt
            prompt = self._build_response_prompt(
                query, retrieved_statements, active_filters, conversation_history
            )
            
            # Generate response
            if self.client:  # LangChain client
                response_text = self.client(prompt)
            else:  # Direct Ollama client
                response = self.ollama_client.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens
                    }
                )
                response_text = response['response']
            
            # Parse and structure response
            return self._parse_response(response_text, retrieved_statements)
            
        except Exception as e:
            self.logger.error(f"Response generation failed: {e}")
            return {
                "response": f"I apologize, but I'm unable to generate a response at the moment: {str(e)}",
                "sources_used": [],
                "confidence": "low"
            }
    
    def _build_response_prompt(
        self,
        query: str,
        statements: List[Dict[str, Any]],
        filters: Dict[str, Any],
        conversation_history: str
    ) -> str:
        """Build comprehensive prompt for Ollama generation"""
        
        # Format statements for context
        context_statements = []
        for i, stmt in enumerate(statements[:10], 1):  # Limit to top 10
            context_statements.append(
                f"[{i}] Statement: {stmt.get('statement', '')}\n"
                f"    Summary: {stmt.get('summary', '')}\n"
                f"    Source: {stmt.get('source', '')} - {stmt.get('title', '')}\n"
                f"    Metadata: Sentiment={stmt.get('sentiment', '')}, Theme={stmt.get('theme', [])}"
            )
        
        active_filters_text = json.dumps(filters, indent=2) if filters else "No active filters"
        
        # Create the prompt
        prompt = f"""You are an expert political analyst providing comprehensive answers about political statements and actions.

USER QUERY: "{query}"

ACTIVE SEARCH FILTERS:
{active_filters_text}

RETRIEVED CONTEXT (Most Relevant):
{chr(10).join(context_statements)}

RECENT CONVERSATION CONTEXT:
{conversation_history or "No previous context"}

INSTRUCTIONS:
1. Provide a comprehensive, well-structured answer to the user's query
2. Base your response primarily on the retrieved statements above
3. Use specific examples and quotes when relevant
4. Include source citations using [1], [2], etc. format referring to the numbered statements above
5. If filters are active, acknowledge what subset of data you're analyzing
6. Maintain objectivity while being informative
7. If the retrieved statements don't fully answer the query, acknowledge limitations
8. Keep your response concise but thorough

RESPONSE:"""
        
        return prompt
    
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
            "response": response.strip(),
            "sources_used": sources_used,
            "confidence": "high" if len(sources_used) > 0 else "medium"
        }


if __name__ == "__main__":
    # Test the Ollama generator
    generator = OllamaResponseGenerator()
    
    if generator.initialize():
        print("✅ Ollama Response Generator initialized successfully!")
        
        # Test generation
        test_query = "What are the politician's views on economic development?"
        test_statements = [{
            "statement": "Economic policies will boost growth and create jobs.",
            "summary": "Economic growth policy",
            "source": "test_source",
            "title": "Test Article"
        }]
        
        result = generator.generate_response(test_query, test_statements, {})
        print(f"Test Response: {result['response'][:100]}...")
    else:
        print("❌ Failed to initialize Ollama generator")