
import logging
from typing import Dict, Any, Optional, AsyncGenerator

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, Context

logger = logging.getLogger(__name__)


class PersianPhiAnswerAgent(BaseAgent):
    """
    Answer Agent using Persian-Phi (amirakhlaghiqqq/PersianPhi).

    Persian-Phi is a fine-tuned version of Phi-3.5-mini specifically optimized for
    Persian/Farsi language. It offers excellent quality with low resource usage.

    Model features:
    - 3.8B parameters (compact)
    - Fine-tuned on Persian dataset (foshati/persian-sft-M)
    - Excellent Persian language quality
    - Low memory footprint (~8GB RAM)
    """

    def __init__(
            self,
            name: str,
            model_name: str = "amirakhlaghiqqq/PersianPhi",
            device: str = "cpu",
            temperature: float = 0.3,
            max_new_tokens: int = 512,
            use_4bit_quantization: bool = True,
    ):
        """
        Initialize the Persian-Phi model.

        Args:
            name: Agent name.
            model_name: HuggingFace model ID (default: PersianPhi).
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

        logger.info(f"Loading Persian-Phi model: {model_name}...")
        logger.info("This may take a few minutes on first run (downloading model ~7.6GB).")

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
                        trust_remote_code=True,
                        device_map="auto" if device == "cuda" else None
                    )
                    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                    self.pipeline = pipeline(
                        "text-generation",
                        model=model,
                        tokenizer=tokenizer,
                        device=0 if device == "cuda" else -1,
                    )
                    logger.info("✅ Persian-Phi loaded with 4-bit quantization.")
                except Exception as e:
                    logger.warning(f"4-bit quantization failed: {e}. Loading without quantization.")
                    self.pipeline = self._load_pipeline(model_name, device)
            else:
                self.pipeline = self._load_pipeline(model_name, device)

            if self.pipeline:
                logger.info("✅ Persian-Phi model loaded successfully!")

        except Exception as e:
            logger.error(f"Failed to load Persian-Phi: {e}")
            self.pipeline = None

    def _load_pipeline(self, model_name: str, device: str) -> Optional[pipeline]:
        """Load the HuggingFace pipeline."""
        try:
            return pipeline(
                "text-generation",
                model=model_name,
                device=0 if device == "cuda" else -1,
                trust_remote_code=True,
            )
        except Exception as e:
            logger.error(f"Pipeline loading failed: {e}")
            return None

    def _fallback_response(self, query: Query, context: Optional[Context] = None) -> str:
        """Simple fallback when the model is unavailable."""
        if context and context.documents:
            first_doc = context.documents[0]
            return (
                f"⚠️ **FALLBACK MODE**: Persian-Phi model is unavailable.\n\n"
                f"Based on the retrieved document:\n\n{first_doc.text[:500]}...\n\n"
                f"(Please check the model installation and try again.)"
            )
        return (
            "⚠️ **FALLBACK MODE**: No context available.\n\n"
            "I couldn't find relevant information to answer your question."
        )

    def _build_prompt(self, context_text: str, query_text: str) -> str:
        """
        Build the prompt for Persian-Phi.
        Uses Phi-3 format with system, user, assistant tokens.
        """
        return f"""<|system|>
You are a helpful and precise AI assistant for a RAG system. 
Answer the user's question based ONLY on the provided context.

Rules:
1. ONLY use information from the context. Do NOT use your own knowledge.
2. If the context does NOT contain the answer, say: "I couldn't find this information in the provided documents."
3. Be concise but thorough. Use bullet points if helpful.
4. Keep your response in the same language as the user's question (Persian/Farsi).
5. Do NOT mention that you are an AI or that you are using RAG.
<|end|>
<|user|>
Context:
{context_text or "No context available."}

User Question: {query_text}

Answer (in Persian):
<|end|>
<|assistant|>
"""

    async def process(
            self,
            query: Query,
            shared_context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Generate a response using Persian-Phi model."""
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
            logger.info(f"PersianPhiAnswerAgent: Generating response for: {query.text[:50]}...")
            response = self.pipeline(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.pipeline.tokenizer.eos_token_id,
                eos_token_id=self.pipeline.tokenizer.eos_token_id,
            )

            # Extract the generated text
            full_text = response[0]["generated_text"]
            response_text = full_text[len(prompt):].strip()

            # If no response was generated, check if we got an empty string
            if not response_text:
                response_text = "متاسفانه نتوانستم پاسخی تولید کنم. لطفاً سوال خود را دوباره مطرح کنید."

            logger.info(f"PersianPhiAnswerAgent: Generated {len(response_text)} characters.")

            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=response_text,
                metadata={
                    "source": "persian_phi",
                    "model": self.model_name,
                    "response_length": len(response_text),
                    "mode": "local_llm"
                }
            )

        except Exception as e:
            logger.exception(f"PersianPhiAnswerAgent crashed: {str(e)}")
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Persian-Phi model failed: {str(e)}"
            )

    async def stream(
            self,
            query: Query,
            shared_context: Optional[Dict[str, Any]] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream the response token by token.
        Note: For local models, we generate the full response first,
        then yield it in chunks for simplicity.
        """
        response = await self.process(query, shared_context)
        if response.success and response.data:
            text = response.data
            for i in range(0, len(text), 10):
                yield text[i:i + 10]
        else:
            yield f"\n\n⚠️ Error: {response.error if response.error else 'Unknown error'}"