"""
Custom embeddings wrapper for Google Gemini API.
Compatible with LangChain's Embeddings interface.
"""
from typing import List
import google.generativeai as genai
from langchain_core.embeddings import Embeddings
from config import Config

class GeminiEmbeddings(Embeddings):
    """Gemini embeddings wrapper for LangChain compatibility."""
    
    def __init__(self, api_key: str = Config.GEMINI_API_KEY):
        """
        Initialize Gemini embeddings.
        
        Args:
            api_key: Google Gemini API key
        """
        genai.configure(api_key=api_key)
        self.model = Config.EMBEDDING_MODEL
        print(f"✓ Gemini Embeddings initialized with model: {self.model}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.
        
        Args:
            texts: List of text strings to embed
        
        Returns:
            List of embedding vectors
        """
        embeddings = []
        batch_size = 100  # Gemini API batch limit
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            for text in batch:
                try:
                    result = genai.embed_content(
                        model=self.model,
                        content=text,
                        task_type="retrieval_document"
                    )
                    embeddings.append(result['embedding'])
                except Exception as e:
                    print(f"Warning: Failed to embed text: {e}")
                    # Fallback: zero vector
                    embeddings.append([0.0] * Config.EMBEDDING_DIMENSION)
            
            if i + batch_size < len(texts):
                print(f"  Embedded {i + batch_size}/{len(texts)} chunks...")
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query.
        
        Args:
            text: Query text to embed
        
        Returns:
            Embedding vector
        """
        try:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_query"
            )
            return result['embedding']
        except Exception as e:
            print(f"Error embedding query: {e}")
            return [0.0] * Config.EMBEDDING_DIMENSION

# Test embeddings
if __name__ == "__main__":
    print("Testing Gemini Embeddings...")
    
    embedder = GeminiEmbeddings()
    
    # Test single query
    test_query = "What is Swiggy's business model?"
    query_embedding = embedder.embed_query(test_query)
    print(f"\nQuery embedding dimension: {len(query_embedding)}")
    print(f"First 5 values: {query_embedding[:5]}")
    
    # Test batch documents
    test_docs = [
        "Swiggy is a food delivery platform.",
        "The company operates in India.",
        "Revenue grew significantly in 2023."
    ]
    doc_embeddings = embedder.embed_documents(test_docs)
    print(f"\nEmbedded {len(doc_embeddings)} documents")
    print(f"Each embedding dimension: {len(doc_embeddings[0])}")
