
import logging
import os
from typing import Dict, Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, PlanOutput

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """
    The Planning Agent powered by NVIDIA Nemotron 3 Ultra (FREE via OpenRouter).

    Responsibilities:
    1. Analyze the user's query.
    2. Review the snippets of retrieved documents.
    3. Decide the MINIMAL number of documents needed to answer accurately.
    4. Fallback to rule-based logic if the LLM is unavailable.

    This design prevents token wastage and improves answer precision.
    """

    def __init__(
            self,
            name: str,
            openrouter_api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            model_name: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    ):
        """
        Initialize the Planner Agent with the free NVIDIA Nemotron 3 Ultra model.

        Args:
            name: Agent identifier (e.g., "Planner_Nemotron3").
            openrouter_api_key: API key from OpenRouter. Reads from env if None.
            base_url: OpenRouter endpoint. Defaults to OpenRouter's v1 URL.
            model_name: The specific model ID. Using the free Ultra version.
        """
        super().__init__(name)

        # Read credentials from environment variables if not provided
        self.api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url or os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.model_name = model_name
        self.llm = None

        # Initialize the LLM if we have an API key
        if self.api_key:
            try:
                # OpenRouter uses the OpenAI SDK format, so we use ChatOpenAI
                # with a custom base_url pointing to OpenRouter.
                self.llm = ChatOpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    model=self.model_name,
                    temperature=0.2,  # Low temperature for consistent, deterministic outputs
                    max_tokens=200,  # We only need a short JSON response
                    timeout=30,  # Prevent hanging requests
                )
                logger.info(f"PlannerAgent: Successfully initialized {model_name} via OpenRouter.")
            except Exception as e:
                logger.error(f"PlannerAgent: Failed to init LLM: {e}. Falling back to rule-based.")
                self.llm = None
        else:
            logger.warning("PlannerAgent: No OPENROUTER_API_KEY found. Running in RULE-BASED mode.")

    def _rule_based_plan(self, query: Query, total_retrieved: int) -> PlanOutput:
        """
        Fallback heuristic logic (No LLM required).

        Decision Rules:
        - Very short query (< 30 chars): Use 1-2 docs.
        - Very long query (> 150 chars): Use 4-6 docs (needs more context).
        - Medium query: Use the default 3 docs.
        """
        query_len = len(query.text)

        if total_retrieved == 0:
            return PlanOutput(
                num_docs_needed=0,
                reasoning="No documents were retrieved from the vector database.",
                decision_source="rule_based"
            )

        if query_len < 30:
            num_docs = min(2, total_retrieved)
            reasoning = "Short and simple query. Minimal context is sufficient."
        elif query_len > 150:
            num_docs = min(6, total_retrieved)
            reasoning = "Long and complex query. Extensive context is required."
        else:
            num_docs = min(3, total_retrieved)
            reasoning = "Moderate query length. Using the default number of documents."

        # Ensure we never ask for more than what we actually have
        num_docs = max(1, num_docs) if total_retrieved > 0 else 0

        return PlanOutput(
            num_docs_needed=num_docs,
            reasoning=reasoning,
            decision_source="rule_based"
        )

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Main execution logic for the Planner Agent.

        Steps:
        1. Fetch the retrieved documents from the shared_context.
        2. If no docs or no LLM -> Use rule-based.
        3. Else -> Use LLM with structured output to decide.
        4. Store the decision back into shared_context for the Reasoner.
        """
        try:
            # Step 1: Extract retrieved documents
            retrieved_docs = shared_context.get("retrieved_docs", [])
            total_retrieved = len(retrieved_docs)

            # Step 2: Handle edge cases (no docs or no LLM)
            if total_retrieved == 0:
                plan = self._rule_based_plan(query, 0)
                logger.info("Planner: No documents available. Set to 0.")
            elif self.llm is None:
                plan = self._rule_based_plan(query, total_retrieved)
                logger.info(f"Planner: Using rule-based logic (LLM unavailable). Chose {plan.num_docs_needed} docs.")
            else:
                # Step 3: ---------- LLM Planning with Structured Output ----------
                try:
                    # 3.1 Bind the Pydantic model to the LLM.
                    # This forces the LLM to return a valid JSON matching our PlanOutput schema.
                    structured_llm = self.llm.with_structured_output(PlanOutput)

                    # 3.2 Prepare the prompt.
                    # We use a system message to set the role and a human message with the data.
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", """You are a precise RAG Planning Agent.
Your ONLY task is to decide the MINIMUM number of documents needed to answer the user's query.

Rules to follow:
- Simple, factual questions (e.g., "What is AI?") -> 1 or 2 docs.
- Complex, analytical questions (e.g., "Compare X and Y with detailed examples") -> 4 to 6 docs.
- Never exceed 10 docs.
- If the query is extremely short, use fewer docs.
- If the query asks for specific details or sources, use more docs.

Provide your reasoning clearly and concisely."""),
                        ("human", """User Query: {query}

Total Retrieved Documents Count: {count}

Relevant Snippets (Top 5):
{snippets}

Based on the above, what is the optimal number of documents to use?""")
                    ])

                    # 3.3 Prepare a summary of the top 5 documents to save tokens.
                    # We truncate each text to 200 characters to fit the context window easily.
                    snippets = []
                    for i, doc in enumerate(retrieved_docs[:5]):
                        text = doc.get("text", "")[:200].replace("\n", " ")
                        snippets.append(f"Doc {i + 1}: {text}...")
                    snippets_text = "\n".join(snippets) if snippets else "No snippets available."

                    # 3.4 Execute the chain.
                    # The LLM will output a PlanOutput object directly (no manual JSON parsing!)
                    chain = prompt | structured_llm
                    plan: PlanOutput = await chain.ainvoke({
                        "query": query.text,
                        "count": total_retrieved,
                        "snippets": snippets_text
                    })

                    # 3.5 Safety clamp:
                    # Ensure the LLM's number is between 0 and total_retrieved.
                    plan.num_docs_needed = max(0, min(plan.num_docs_needed, total_retrieved))
                    plan.decision_source = "llm"

                    logger.info(f"Planner: LLM decided to use {plan.num_docs_needed} docs. Reason: {plan.reasoning}")

                except Exception as llm_err:
                    # Fallback to rule-based if the LLM call fails for any reason
                    logger.error(f"Planner: LLM call failed ({llm_err}). Falling back to rule-based.")
                    plan = self._rule_based_plan(query, total_retrieved)

            # Step 4: Share the decision with the rest of the pipeline.
            if shared_context is not None:
                shared_context["num_docs_needed"] = plan.num_docs_needed
                shared_context["planner_reasoning"] = plan.reasoning
                shared_context["planner_decision_source"] = plan.decision_source

            # Step 5: Return the standardized response for logging and monitoring.
            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=plan.model_dump(),
                metadata={
                    "decision_source": plan.decision_source,
                    "total_retrieved": total_retrieved,
                    "num_docs_needed": plan.num_docs_needed
                }
            )

        except Exception as e:
            # Catch any catastrophic errors (e.g., memory issues, type mismatches)
            logger.exception(f"PlannerAgent crashed unexpectedly: {str(e)}")
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Planning failed: {str(e)}"
            )