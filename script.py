# Install required libraries first if you haven't:
# pip install openai numpy scikit-learn

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# Step 1: Query Processor Agent
# -------------------------
class QueryProcessorAgent:
    def process(self, query: str) -> str:
        """Process the user's query (here, simply returning the query)."""
        return query.lower().strip()

# -------------------------
# Step 2: Retriever Agent
# -------------------------
class RetrieverAgent:
    def __init__(self, documents):
        self.documents = documents
        # Precompute document vectors (simple bag-of-words vectors)
        self.doc_vectors = [self.vectorize(doc) for doc in documents]

    def vectorize(self, text):
        # Simple vectorization: character-level vector
        vector = np.zeros(128)
        for char in text:
            vector[ord(char) % 128] += 1
        return vector

    def retrieve(self, query):
        query_vector = self.vectorize(query)
        # Compute cosine similarity
        similarities = cosine_similarity([query_vector], self.doc_vectors)
        best_index = np.argmax(similarities)
        return self.documents[best_index]

# -------------------------
# Step 3: LLM Responder Agent
# -------------------------
class LLMResponderAgent:
    def __init__(self):
        pass

    def generate(self, query, context):
        """Generate a simple response using context (mocked LLM)."""
        return f"Answer to '{query}' based on context: '{context}'"

# -------------------------
# Step 4: RAG Pipeline
# -------------------------
class RAGPipeline:
    def __init__(self, documents):
        self.query_agent = QueryProcessorAgent()
        self.retriever_agent = RetrieverAgent(documents)
        self.llm_agent = LLMResponderAgent()

    def run(self, query):
        processed_query = self.query_agent.process(query)
        context = self.retriever_agent.retrieve(processed_query)
        answer = self.llm_agent.generate(processed_query, context)
        return answer

# -------------------------
# Step 5: Sample Usage
# -------------------------
if __name__ == "__main__":
    # Sample knowledge documents
    documents = [
        "Python is a high-level programming language.",
        "OpenAI develops artificial intelligence models.",
        "RAG stands for Retrieval-Augmented Generation.",
        "Cosine similarity measures vector similarity."
    ]

    rag_pipeline = RAGPipeline(documents)

    # Sample user queries
    queries = [
        "What is RAG?",
        "Tell me about OpenAI.",
        "How to measure similarity?"
    ]

    for q in queries:
        response = rag_pipeline.run(q)
        print(response)
