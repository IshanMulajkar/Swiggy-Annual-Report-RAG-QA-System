"""
Embeddings and Vector Store Manager using Chroma with Gemini embeddings.
Handles embedding generation, vector storage, and persistence.
"""
import os
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
from langchain_community.vectorstores import Chroma
from config import Config
from gemini_embeddings import GeminiEmbeddings

class EmbeddingsManager:
    def __init__(self, persist_directory: str = Config.CHROMA_PERSIST_DIR):
        """
        Initialize embeddings manager with Chroma vector store and Gemini embeddings.
        
        Args:
            persist_directory: Path to persist Chroma database
        """
        self.persist_directory = persist_directory
        self.collection_name = Config.COLLECTION_NAME
        
        # Initialize Gemini embeddings
        self.embeddings = GeminiEmbeddings()
        
        # Initialize Chroma client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        self.vectorstore = None
        print(f"Embeddings manager initialized. Persist dir: {persist_directory}")
    
    def create_vectorstore(self, chunks: List[Dict[str, any]]) -> None:
        """
        Create vector store from document chunks.
        
        Args:
            chunks: List of chunk dicts from DocumentProcessor
        """
        if not chunks:
            raise ValueError("No chunks provided to create vectorstore")
        
        print(f"Creating embeddings for {len(chunks)} chunks using Gemini...")
        
        # Prepare texts and metadata
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in chunks
        ]
        
        # Create Chroma vectorstore
        self.vectorstore = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            client=self.client
        )
        
        print(f"✓ Vector store created with {len(chunks)} chunks")
        print(f"✓ Persisted to: {self.persist_directory}")
    
    def load_vectorstore(self) -> bool:
        """
        Load existing vector store from disk.
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if not os.path.exists(self.persist_directory):
                print(f"Persist directory not found: {self.persist_directory}")
                return False
            
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
                client=self.client
            )
            
            # Verify collection exists and has data
            collection = self.client.get_collection(self.collection_name)
            count = collection.count()
            
            if count == 0:
                print("Warning: Vector store is empty")
                return False
            
            print(f"✓ Loaded vector store with {count} chunks")
            return True
            
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return False
    
    def get_vectorstore(self):
        """Get the vector store instance."""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore() or load_vectorstore() first.")
        return self.vectorstore
    
    def reset_vectorstore(self):
        """Delete existing vector store (useful for rebuilding)."""
        try:
            self.client.delete_collection(self.collection_name)
            print(f"✓ Deleted collection: {self.collection_name}")
        except Exception as e:
            print(f"Note: Could not delete collection (may not exist): {e}")

# Build script for creating the vector database
if __name__ == "__main__":
    from document_processor import DocumentProcessor
    
    print("=" * 60)
    print("Building Swiggy RAG Vector Database with Gemini")
    print("=" * 60)
    
    # Step 1: Process documents
    print("\n[1/3] Processing PDF...")
    processor = DocumentProcessor()
    chunks = processor.process()
    
    # Step 2: Create embeddings and vector store
    print("\n[2/3] Creating embeddings and vector store with Gemini...")
    manager = EmbeddingsManager()
    
    # Reset if exists (for clean rebuild)
    manager.reset_vectorstore()
    
    # Create new vectorstore
    manager.create_vectorstore(chunks)
    
    # Step 3: Verify
    print("\n[3/3] Verifying vector store...")
    manager_verify = EmbeddingsManager()
    if manager_verify.load_vectorstore():
        print("\n✓ SUCCESS: Vector database ready for queries!")
        print(f"Location: {Config.CHROMA_PERSIST_DIR}")
    else:
        print("\n✗ ERROR: Failed to verify vector store")
    
    print("=" * 60)
