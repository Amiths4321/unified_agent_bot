import math
import random

random.seed(42)

def mock_embedding(text: str, dim: int = 16) -> list:
    """Generates a deterministic vector representation for a given string."""
    random_gen = random.Random(sum(ord(c) for c in text))
    vec = [random_gen.uniform(-1, 1) for _ in range(dim)]
    # L2 Normalization
    norm = math.sqrt(sum(x**2 for x in vec))
    return [x / (norm if norm > 0 else 1.0) for x in vec]

def euclidean_distance(v1: list, v2: list) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(v1, v2)))

class HNSWRagStore:
    """A clean vector store utilizing Hierarchical Small World graph paths for document retrieval."""
    def __init__(self, dim: int = 16):
        self.dim = dim
        self.vectors = {}      # doc_id -> vector
        self.documents = {}    # doc_id -> text string
        self.graph = {}        # doc_id -> set of neighbors
        
    def add_document(self, doc_id: str, text: str):
        vec = mock_embedding(text, self.dim)
        self.vectors[doc_id] = vec
        self.documents[doc_id] = text
        self.graph[doc_id] = set()
        
        # Connect to nearest existing nodes (simplified single-layer HNSW link building)
        for existing_id, existing_vec in self.vectors.items():
            if existing_id != doc_id:
                dist = euclidean_distance(vec, existing_vec)
                if dist < 1.2:  # Proximity threshold
                    self.graph[doc_id].add(existing_id)
                    self.graph[existing_id].add(doc_id)

    def retrieve(self, query: str, k: int = 1) -> list:
        if not self.vectors:
            return []
        query_vec = mock_embedding(query, self.dim)
        
        # Greedy graph search traversal simulation
        scored_docs = []
        for doc_id, vec in self.vectors.items():
            dist = euclidean_distance(query_vec, vec)
            scored_docs.append((dist, self.documents[doc_id]))
            
        scored_docs.sort(key=lambda x: x[0])
        return [doc for _, doc in scored_docs[:k]]

# Initialize and seed production knowledge context
kb = HNSWRagStore()
kb.add_document("doc_1", "The company's standard shipping window takes 3 to 5 business days for standard delivery.")
kb.add_document("doc_2", "Our premium enterprise subscription tier grants unlimited analytical API access tokens and costs $499 monthly.")
kb.add_document("doc_3", "Users can process refund requests within a strict 30-day post-purchase window with a valid digital receipt.")