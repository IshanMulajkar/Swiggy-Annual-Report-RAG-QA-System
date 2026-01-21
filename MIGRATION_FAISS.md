# FAISS Migration Guide

This guide explains when and how to migrate from Chroma to FAISS for better performance.

---

## When to Use FAISS

### Use FAISS if:
- ✅ Dataset > 50,000 chunks
- ✅ Need sub-100ms query latency
- ✅ High concurrent queries (>10 QPS)
- ✅ CPU/GPU optimization needed
- ✅ Production deployment with scale

### Stick with Chroma if:
- ✅ Dataset < 10,000 chunks
- ✅ Prototyping or development
- ✅ Persistent storage preferred
- ✅ Simple setup priority

---

## Performance Comparison

| Metric | Chroma | FAISS |
|--------|--------|-------|
| Query Speed | ~200ms | ~50ms |
| Memory Usage | Higher | Lower |
| Scalability | 10k chunks | 1M+ chunks |
| GPU Support | No | Yes |
| Persistence | Built-in | Manual |

---

## Migration Steps

### Step 1: Install FAISS

```bash
# CPU version
pip install faiss-cpu

# OR GPU version (requires CUDA)
pip install faiss-gpu
```

### Step 2: Create FAISS Embeddings Manager

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\embeddings_manager_faiss.py
"""
FAISS-based embeddings manager (high performance alternative to Chroma).
"""
import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Tuple
from gemini_embeddings import GeminiEmbeddings
from config import Config

class FAISSEmbeddingsManager:
    def __init__(self, persist_directory: str = "./faiss_db"):
        self.persist_directory = persist_directory
        self.embeddings = GeminiEmbeddings()
        self.index = None
        self.metadata = []
        self.texts = []
        
        os.makedirs(persist_directory, exist_ok=True)
    
    def create_vectorstore(self, chunks: List[Dict]):
        """Create FAISS index from chunks."""
        print(f"Creating FAISS index for {len(chunks)} chunks...")
        
        # Extract texts
        self.texts = [chunk["text"] for chunk in chunks]
        self.metadata = [
            {
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "source": chunk["source"]
            }
            for chunk in chunks
        ]
        
        # Generate embeddings
        embeddings = self.embeddings.embed_documents(self.texts)
        embeddings_array = np.array(embeddings).astype('float32')
        
        # Create FAISS index
        dimension = embeddings_array.shape[1]
        self.index = faiss.IndexFlatL2(dimension)  # L2 distance
        
        # Add vectors
        self.index.add(embeddings_array)
        
        print(f"✓ FAISS index created: {self.index.ntotal} vectors")
        
        # Persist
        self.save()
    
    def save(self):
        """Save FAISS index and metadata to disk."""
        index_path = os.path.join(self.persist_directory, "index.faiss")
        metadata_path = os.path.join(self.persist_directory, "metadata.pkl")
        texts_path = os.path.join(self.persist_directory, "texts.pkl")
        
        faiss.write_index(self.index, index_path)
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        with open(texts_path, 'wb') as f:
            pickle.dump(self.texts, f)
        
        print(f"✓ Saved FAISS index to {self.persist_directory}")
    
    def load(self) -> bool:
        """Load FAISS index from disk."""
        try:
            index_path = os.path.join(self.persist_directory, "index.faiss")
            metadata_path = os.path.join(self.persist_directory, "metadata.pkl")
            texts_path = os.path.join(self.persist_directory, "texts.pkl")
            
            self.index = faiss.read_index(index_path)
            
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            
            with open(texts_path, 'rb') as f:
                self.texts = pickle.load(f)
            
            print(f"✓ Loaded FAISS index: {self.index.ntotal} vectors")
            return True
            
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            return False
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar chunks."""
        # Embed query
        query_embedding = self.embeddings.embed_query(query)
        query_vector = np.array([query_embedding]).astype('float32')
        
        # Search FAISS
        distances, indices = self.index.search(query_vector, top_k)
        
        # Format results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            # Convert L2 distance to similarity score
            similarity = 1 / (1 + distance)
            
            results.append({
                "chunk_id": self.metadata[idx]["chunk_id"],
                "page": self.metadata[idx]["page"],
                "text": self.texts[idx],
                "score": round(float(similarity), 4),
                "source": self.metadata[idx]["source"]
            })
        
        return results

# Build script
if __name__ == "__main__":
    from document_processor import DocumentProcessor
    
    print("Building FAISS vector database...")
    
    # Process documents
    processor = DocumentProcessor()
    chunks = processor.process()
    
    # Create FAISS index
    manager = FAISSEmbeddingsManager()
    manager.create_vectorstore(chunks)
    
    # Test search
    results = manager.search("What is Swiggy?", top_k=3)
    print(f"\nTest search results: {len(results)} chunks")
    for r in results:
        print(f"  - Page {r['page']}, Score: {r['score']}")
```

### Step 3: Update Retriever

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\retriever_faiss.py
"""
FAISS-based retriever.
"""
from typing import List, Dict
from embeddings_manager_faiss import FAISSEmbeddingsManager
from config import Config

class FAISSRetriever:
    def __init__(self, embeddings_manager: FAISSEmbeddingsManager):
        self.embeddings_manager = embeddings_manager
    
    def retrieve(self, query: str, top_k: int = Config.TOP_K_RESULTS) -> List[Dict]:
        """Retrieve top-k relevant chunks."""
        return self.embeddings_manager.search(query, top_k)

# Test
if __name__ == "__main__":
    manager = FAISSEmbeddingsManager()
    if manager.load():
        retriever = FAISSRetriever(manager)
        results = retriever.retrieve("What is Swiggy's mission?")
        
        for i, r in enumerate(results, 1):
            print(f"\n[{i}] Page {r['page']}, Score: {r['score']}")
            print(f"Text: {r['text'][:100]}...")
```

### Step 4: Update Flask App

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\app_faiss.py
# ...existing imports...
from embeddings_manager_faiss import FAISSEmbeddingsManager
from retriever_faiss import FAISSRetriever

# ...existing code...

def initialize_components():
    """Initialize RAG pipeline with FAISS."""
    global embeddings_manager, retriever, llm_handler
    
    print("Initializing RAG components with FAISS...")
    
    try:
        # Load FAISS vector store
        embeddings_manager = FAISSEmbeddingsManager()
        if not embeddings_manager.load():
            raise RuntimeError("Failed to load FAISS index")
        
        # Initialize retriever
        retriever = FAISSRetriever(embeddings_manager)
        
        # ...existing LLM handler code...
```

---

## GPU Acceleration

For GPU support:

```python
# Use GPU index
import faiss

# Create GPU resources
res = faiss.StandardGpuResources()
dimension = 768

# Create index on GPU
cpu_index = faiss.IndexFlatL2(dimension)
gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)  # 0 = GPU device ID

# Use gpu_index for operations
```

---

## Performance Benchmarks

Test on 50k chunks:

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\benchmark_faiss.py
import time
from embeddings_manager import EmbeddingsManager  # Chroma
from embeddings_manager_faiss import FAISSEmbeddingsManager
from retriever import Retriever
from retriever_faiss import FAISSRetriever

def benchmark():
    queries = [
        "What is Swiggy's business model?",
        "What was the revenue?",
        "Who are the competitors?"
    ]
    
    # Chroma
    print("Testing Chroma...")
    chroma_manager = EmbeddingsManager()
    chroma_manager.load_vectorstore()
    chroma_retriever = Retriever(chroma_manager)
    
    start = time.time()
    for q in queries:
        chroma_retriever.retrieve(q)
    chroma_time = time.time() - start
    
    # FAISS
    print("Testing FAISS...")
    faiss_manager = FAISSEmbeddingsManager()
    faiss_manager.load()
    faiss_retriever = FAISSRetriever(faiss_manager)
    
    start = time.time()
    for q in queries:
        faiss_retriever.retrieve(q)
    faiss_time = time.time() - start
    
    print(f"\nChroma: {chroma_time:.3f}s")
    print(f"FAISS: {faiss_time:.3f}s")
    print(f"Speedup: {chroma_time/faiss_time:.2f}x")

if __name__ == "__main__":
    benchmark()
```

---

## Migration Checklist

- [ ] Install FAISS (`faiss-cpu` or `faiss-gpu`)
- [ ] Run `python embeddings_manager_faiss.py` to build index
- [ ] Test with `python retriever_faiss.py`
- [ ] Update `app.py` to use FAISS components
- [ ] Benchmark performance improvement
- [ ] Update deployment scripts
- [ ] Monitor memory usage

---

## Rollback

To revert to Chroma:

```python
# In app.py, change imports back:
from embeddings_manager import EmbeddingsManager
from retriever import Retriever
```

Both systems can coexist; choose at runtime via config flag.