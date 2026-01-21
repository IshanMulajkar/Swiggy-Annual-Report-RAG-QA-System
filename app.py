"""
Flask microservice for Swiggy RAG QA system.
Provides REST API endpoint for question answering.
"""
from flask import Flask, request, jsonify
from embeddings_manager import EmbeddingsManager
from retriever import Retriever
from llm_handler import LLMHandler
from config import Config
import traceback

# Initialize Flask app
app = Flask(__name__)

# Global components (loaded once at startup)
embeddings_manager = None
retriever = None
llm_handler = None

def initialize_components():
    """Initialize RAG pipeline components."""
    global embeddings_manager, retriever, llm_handler
    
    print("Initializing RAG components...")
    
    try:
        # Load vector store
        embeddings_manager = EmbeddingsManager()
        if not embeddings_manager.load_vectorstore():
            raise RuntimeError("Failed to load vector store. Run embeddings_manager.py first.")
        
        # Initialize retriever
        retriever = Retriever(embeddings_manager)
        
        # Initialize LLM handler
        llm_handler = LLMHandler()
        
        print("✓ All components initialized successfully")
        return True
        
    except Exception as e:
        print(f"✗ Error initializing components: {e}")
        traceback.print_exc()
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Swiggy RAG QA",
        "model": Config.GEMINI_MODEL,
        "vector_store": "Chroma"
    }), 200

@app.route('/qa', methods=['POST'])
def question_answer():
    """
    Main QA endpoint.
    
    Request JSON:
    {
        "question": "What is Swiggy's revenue?",
        "top_k": 5  # optional, default from config
    }
    
    Response JSON:
    {
        "question": "...",
        "answer": "...",
        "sources": [...],
        "llm_prompt_used": "...",
        "warnings": []
    }
    """
    try:
        # Parse request
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({
                "error": "Missing 'question' field in request body"
            }), 400
        
        question = data['question'].strip()
        top_k = data.get('top_k', Config.TOP_K_RESULTS)
        
        if not question:
            return jsonify({
                "error": "Question cannot be empty"
            }), 400
        
        # Step 1: Retrieve relevant chunks
        print(f"\n[Query] {question}")
        retrieved_chunks = retriever.retrieve(question, top_k=top_k)
        print(f"[Retrieval] Found {len(retrieved_chunks)} chunks")
        
        # Step 2: Generate answer with LLM
        answer, prompt_used = llm_handler.generate_answer(question, retrieved_chunks)
        print(f"[Answer] Generated ({len(answer)} chars)")
        
        # Step 3: Format response
        warnings = []
        
        # Check for low similarity scores
        low_score_chunks = [c for c in retrieved_chunks if c['score'] < 0.6]
        if low_score_chunks:
            warnings.append(f"{len(low_score_chunks)} chunks had low similarity scores (<0.6)")
        
        response = llm_handler.format_response(
            query=question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            prompt_used=prompt_used,
            warnings=warnings
        )
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"Error processing request: {e}")
        traceback.print_exc()
        return jsonify({
            "error": "Internal server error",
            "details": str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get statistics about the vector store."""
    try:
        collection = embeddings_manager.client.get_collection(Config.COLLECTION_NAME)
        count = collection.count()
        
        return jsonify({
            "total_chunks": count,
            "collection_name": Config.COLLECTION_NAME,
            "embedding_model": Config.EMBEDDING_MODEL,
            "llm_model": Config.GEMINI_MODEL
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("Starting Swiggy RAG QA Flask Server")
    print("=" * 60)
    
    # Initialize components
    if not initialize_components():
        print("Failed to initialize. Exiting.")
        exit(1)
    
    print(f"\n✓ Server starting on {Config.FLASK_HOST}:{Config.FLASK_PORT}")
    print(f"✓ Endpoints: /health, /qa, /stats\n")
    
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG
    )
