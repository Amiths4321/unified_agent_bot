from rag_engine import kb

class AnalyticalAgent:
    """Autonomous routing hub orchestrating tool execution and intent classification."""
    def __init__(self):
        self.tools = {"knowledge_base_search": kb.retrieve}

    def process_query(self, user_input: str) -> dict:
        # Determine intent (Simulating LLM routing thoughts)
        input_lower = user_input.lower()
        
        if any(word in input_lower for word in ["shipping", "cost", "price", "premium", "refund", "api"]):
            thought = "Thought: User is asking about specific corporate operational data. Triggering knowledge_base_search tool."
            tool_output = self.tools["knowledge_base_search"](user_input, k=1)
            context = tool_output[0] if tool_output else "No matching context found."
            
            # Synthesize answer (Simulated LLM Generation)
            response = f"Based on our internal documents: {context}"
            source = "Knowledge Base Tool"
        else:
            thought = "Thought: Input is standard conversational prose. Resolving immediately using base parametric knowledge."
            response = "Hello! I am an intelligent assistant. I can help answer specific questions about our shipping windows, subscription prices, or refund policies."
            context = "N/A"
            source = "Parametric Knowledge Store"

        return {
            "thought": thought,
            "response": response,
            "context_used": context,
            "source": source
        }
class RealTimeEvaluator:
    """Validates systemic output safety, factual grounding, and retrieval relevance."""
    @staticmethod
    def evaluate_faithfulness(context: str, response: str) -> float:
        """Measures whether the generated response stays grounded within the retrieved context."""
        if context == "N/A":
            return 1.0
            
        context_words = set(context.lower().replace(".", "").split())
        response_words = response.lower().replace(".", "").split()
        
        keywords = [w for w in response_words if len(w) > 4]
        if not keywords:
            return 1.0
            
        matches = sum(1 for w in keywords if w in context_words)
        return round(matches / len(keywords), 2)

    @staticmethod
    def calculate_relevance(query: str, context: str) -> float:
        """Measures how well the retrieved documentation aligns with the user's intent."""
        if context == "N/A":
            return 1.0
        query_words = set(query.lower().split())
        context_words = set(context.lower().split())
        
        intersection = query_words.intersection(context_words)
        if not query_words:
            return 0.0
        return round(len(intersection) / len(query_words), 2)