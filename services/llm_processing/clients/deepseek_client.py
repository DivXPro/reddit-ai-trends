"""
DeepSeek API Client

This module provides functionality to interact with the DeepSeek API for LLM processing.
"""

import os
import sys
import logging
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from config import LLM_PROVIDERS
from services.llm_processing.clients.base_client import BaseLLMClient, retry_on_empty_response

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DeepSeekClient(BaseLLMClient):
    """Client for interacting with the DeepSeek API."""

    def __init__(self):
        """Initialize the DeepSeek API client using credentials from config."""
        super().__init__()

        # Get DeepSeek config
        config = LLM_PROVIDERS.get("deepseek", {})

        self.api_key = config.get("api_key")
        if not self.api_key:
            raise ValueError("DeepSeek API key not found in configuration")
        
        # Initialize OpenAI client with DeepSeek base URL
        self.client = OpenAI(
            base_url="https://api.deepseek.com/v1",
            api_key=self.api_key
        )

        # Get settings from config
        self.model = config.get("model", "deepseek-chat")
        self.temperature = config.get("temperature", 1.0)
        self.max_tokens = config.get("max_tokens", 4096)

        logger.info(f"DeepSeek API client initialized with model: {self.model}")

    @retry_on_empty_response(max_retries=10, retry_delay=10)
    def generate_text(self,
                     prompt: str,
                     temperature: Optional[float] = None,
                     max_tokens: Optional[int] = None) -> str:
        """
        Generate text using the DeepSeek API.

        Args:
            prompt: The prompt to send to the model
            temperature: Optional temperature override
            max_tokens: Optional max tokens override

        Returns:
            Generated text
        """
        # Use provided parameters or defaults
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        logger.info(f"Generating text with model: {self.model}, temperature: {temp}, max_tokens: {tokens}")

        # Call the DeepSeek API via OpenAI SDK
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that provides accurate and factual information."},
                {"role": "user", "content": prompt}
            ],
            temperature=temp,
            max_tokens=tokens
        )

        # Extract the generated text
        generated_text = response.choices[0].message.content

        # Clean the response using base class method
        generated_text = self._clean_response(generated_text) if generated_text else ""

        logger.info(f"Successfully generated text ({len(generated_text)} chars)")
        return generated_text
