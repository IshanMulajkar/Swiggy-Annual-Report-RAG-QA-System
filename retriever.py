"""
Semantic retrieval module with similarity scoring.
Retrieves relevant chunks from the vector store.
"""
from typing import List, Dict, Tuple
from langchain_core.documents import Document
from embeddings_manager import EmbeddingsManager
from config import Config

class Retriever:
    def __init__(self, embeddings_manager: EmbeddingsManager):
        """
        Initialize retriever with an embeddings manager.
        
        Args:
            embeddings_manager: Initialized EmbeddingsManager instance
        """
        self.embeddings_manager = embeddings_manager
        self.vectorstore = embeddings_manager.get_vectorstore()
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = Config.TOP_K_RESULTS
    ) -> List[Dict[str, any]]:
        """
        Retrieve top-k relevant chunks with similarity scores.
        
        Args:
            query: User question
            top_k: Number of chunks to retrieve
        
        Returns:
            List of dicts: [{
                "chunk_id": str,
                "page": int,
                "text": str,
                "score": float,
                "source": str
            }, ...]
        """
        # Perform similarity search with scores
        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=top_k
        )
        
        # Format results
        retrieved_chunks = []
        for doc, score in results:
            # Chroma returns distance, convert to similarity (1 - distance/2)
            # Assuming L2 distance normalized to [0, 2]
            similarity_score = max(0.0, 1.0 - (score / 2.0))
            
            retrieved_chunks.append({
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "page": doc.metadata.get("page", 0),
                "text": doc.page_content,
                "score": round(similarity_score, 4),
                "source": doc.metadata.get("source", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0)
            })
        
        return retrieved_chunks
    
    def retrieve_with_threshold(
        self,
        query: str,
        top_k: int = Config.TOP_K_RESULTS,
        min_score: float = 0.5
    ) -> Tuple[List[Dict[str, any]], bool]:
        """
        Retrieve chunks and check if minimum quality threshold is met.
        
        Args:
            query: User question
            top_k: Number of chunks to retrieve
            min_score: Minimum similarity score threshold
        
        Returns:
            Tuple of (retrieved_chunks, is_answerable)
        """
        chunks = self.retrieve(query, top_k)
        
        # Check if any chunk meets minimum score
        is_answerable = any(chunk["score"] >= min_score for chunk in chunks)
        
        return chunks, is_answerable

# Test retrieval
if __name__ == "__main__":
    print("Testing Retriever...")
    
    # Load existing vector store
    manager = EmbeddingsManager()
    if not manager.load_vectorstore():
        print("Error: Vector store not found. Run embeddings_manager.py first.")
        exit(1)
    
    # Initialize retriever
    retriever = Retriever(manager)
    
    # Test queries
    test_queries = [
        "What is Swiggy's business model?",
        "What were the key financial highlights?",
        "Who are Swiggy's competitors?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        
        results = retriever.retrieve(query, top_k=3)
        
        for i, chunk in enumerate(results, 1):
            print(f"\n[Result {i}]")
            print(f"  Score: {chunk['score']}")
            print(f"  Page: {chunk['page']}")
            print(f"  Chunk ID: {chunk['chunk_id']}")
            print(f"  Text preview: {chunk['text'][:150]}...")
