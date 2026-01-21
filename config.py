"""
Configuration management for the Swiggy RAG QA system.
Loads settings from environment variables with secure defaults.
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # API Keys (never hardcode)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not found. Please set it in .env file or environment."
        )
    
    # Model configurations - Gemini
    GEMINI_MODEL = "gemini-2.5-flash-lite"
    GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    LLM_TEMPERATURE = 0  # Deterministic outputs
    LLM_MAX_TOKENS = 1000
    
    # Embedding model - Using Gemini embeddings
    EMBEDDING_MODEL = "models/text-embedding-004"
    EMBEDDING_DIMENSION = 768
    
    # Document processing
    CHUNK_SIZE = 1000  # Characters per chunk
    CHUNK_OVERLAP = 200  # Overlap between chunks
    PDF_PATH = "data/swiggy_annual_report.pdf"
    
    # Vector database
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME = "swiggy_report"
    TOP_K_RESULTS = 5  # Number of chunks to retrieve
    
    # Flask server
    FLASK_HOST = "0.0.0.0"
    FLASK_PORT = 5000
    FLASK_DEBUG = False
    
    # Answer template
    ANSWER_NOT_FOUND = "I don't know — not in the report."
    
    @staticmethod
    def validate():
        """Validate critical configurations."""
        if not os.path.exists(Config.PDF_PATH):
            print(f"Warning: PDF not found at {Config.PDF_PATH}")
        return True

# Validate on import
Config.validate()
