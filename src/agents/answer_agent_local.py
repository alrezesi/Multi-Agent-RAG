
import logging
from typing import Dict, Any, Optional, AsyncGenerator

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, Context

logger = logging.getLogger(__name__)


class LocalAnswerAgent(BaseAgent):
    """
    Answer Agent using Google's Gemma 2 2B (lightweight, multilingual).

    Gemma 2 2B features:
    - 2.6B parameters (compact)
    - Multilingual support (good Persian/Farsi)
    - Fast inference on CPU
    - Low memory footprint (~1.5GB, ~800MB with 4-bit)
    - Stable tokenizer (no custom code issues)

    Model ID: google/gemma-2-2b-it
    """

    def __init__(
            self,
            name: str,
            model_name: str = "google/gemma-2-2b-it",
            device: str = "cpu",
            temperature: float = 0.3,
            max_new_tokens: int = 512,
            use_4bit_quantization: bool = True,
    ):
        """
        Initialize the Gemma 2 model.

        Args:
            name: Agent name.
            model_name: HuggingFace model ID (default: google/gemma-2-2b-it).
            device: "cpu" or "cuda" if GPU available.
            temperature: Controls randomness (0.0 - 1.0).
            max_new_tokens: Maximum tokens to generate.
            use_4bit_quantization: Use 4-bit to reduce memory usage.
        """
        super().__init__(name)

        self.model_name = model_name
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.pipeline = None

        logger.info(f"Loading Gemma 2 model: {model_name}...")
        logger.info("This may take a few minutes on first run (downloading model ~1.5GB).")

        try:
            # Try 4-bit quantization to save memory
            if use_4bit_quantization and device == "cpu":
                try:
                    from transformers import BitsAndBytesConfig
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float32,
                    )
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        quantization_config=quantization_config,
                        device_map="auto" if device == "cuda" else None
                    )
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self.pipeline = pipeline(
                        "text-generation",
                        model=model,
                        tokenizer=tokenizer,
                        device=0 if device == "cuda" else -1,
                    )
                    logger.info("✅ Gemma 2 loaded with 4-bit quantization.")
                except Exception as e:
                    logger.warning(f"4-bit quantization failed: {e}. Loading without quantization.")
                    self.pipeline = self._load_pipeline(model_name, device)
            else:
                self.pipeline = self._load_pipeline(model_name, device)

            if self.pipeline:
                logger.info("✅ Gemma 2 model loaded successfully!")

        except Exception as e:
            logger.error(f"Failed to load Gemma 2: {e}")
            self.pipeline = None

    def _load_pipeline(self, model_name: str, device: str) -> Optional[pipeline]:
        """Load the HuggingFace pipeline."""
        try:
            return pipeline(
                "text-generation",
                model=model_name,
                device=0 if device == "cuda" else -1,
            )
        except Exception as e:
            logger.error(f"Pipeline loading failed: {e}")
            return None

    def _fallback_response(self, query: Query, context: Optional[Context] = None) -> str:
        """Simple fallback when the model is unavailable."""
        if context and context.documents:
            first_doc = context.documents[0]
            return (
                f"⚠️ **FALLBACK MODE**: Gemma 2 model is unavailable.\n\n"
                f"Based on the retrieved document:\n\n{first_doc.text[:500]}...\n\n"
                f"(Please check the model installation and try again.)"
            )
        return (
            "⚠️ **FALLBACK MODE**: No context available.\n\n"
            "I couldn't find relevant information to answer your question."
        )

    def _build_prompt(self, context_text: str, query_text: str) -> str:
        """
        Build the prompt for Gemma 2.
        Uses the standard chat template.
        """
        return f"""<start_of_turn>user
Context:
{context_text or "No context available."}

User Question: {query_text}

Answer the question based ONLY on the context above. If the answer is not in the context, say "I couldn't find this information in the provided documents." Keep your response in Persian/Farsi.
<end_of_turn>
<start_of_turn>model
"""

    async def process(
            self,
            query: Query,
            shared_context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Generate a response using Gemma 2 model."""
        try:
            # Extract context
            context_data = shared_context.get("final_context")
            if context_data:
                context = Context(**context_data)
            else:
                context = Context(documents=[], combined_text="")

            # Fallback if no pipeline
            if self.pipeline is None:
                response_text = self._fallback_response(query, context)
                return AgentResponse(
                    agent_name=self.name,
                    success=True,
                    data=response_text,
                    metadata={"source": "fallback", "mode": "fallback"}
                )

            # Build the prompt
            prompt = self._build_prompt(context.combined_text, query.text)

            # Generate response
            logger.info(f"LocalAnswerAgent: Generating response for: {query.text[:50]}...")
            response = self.pipeline(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.pipeline.tokenizer.eos_token_id,
            )

            # Extract the generated text
            full_text = response[0]["generated_text"]
            # Remove the prompt part
            response_text = full_text[len(prompt):].strip()

            # If no response was generated
            if not response_text:
                response_text = "متاسفانه نتوانستم پاسخی تولید کنم. لطفاً سوال خود را دوباره مطرح کنید."

            logger.info(f"LocalAnswerAgent: Generated {len(response_text)} characters.")

            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=response_text,
                metadata={
                    "source": "gemma_2",
                    "model": self.model_name,
                    "response_length": len(response_text),
                    "mode": "local_llm"
                }
            )

        except Exception as e:
            logger.exception(f"LocalAnswerAgent crashed: {str(e)}")
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Gemma 2 model failed: {str(e)}"
            )

    async def stream(
            self,
            query: Query,
            shared_context: Optional[Dict[str, Any]] = None
    ) -> AsyncGenerator[str, None]:
        """Stream the response token by token."""
        response = await self.process(query, shared_context)
        if response.success and response.data:
            text = response.data
            for i in range(0, len(text), 10):
                yield text[i:i + 10]
        else:
            yield f"\n\n⚠️ Error: {response.error if response.error else 'Unknown error'}"