"""
Unit tests for the RAG pipeline.
Tests: document processing -> embeddings -> retrieval -> answer generation
"""
import unittest
import os
from document_processor import DocumentProcessor
from embeddings_manager import EmbeddingsManager
from retriever import Retriever
from llm_handler import LLMHandler
from config import Config

class TestDocumentProcessing(unittest.TestCase):
    """Test document loading and chunking."""
    
    def setUp(self):
        self.processor = DocumentProcessor()
    
    def test_pdf_exists(self):
        """Test that PDF file exists."""
        self.assertTrue(
            os.path.exists(Config.PDF_PATH),
            f"PDF not found at {Config.PDF_PATH}"
        )
    
    def test_load_pdf(self):
        """Test PDF loading."""
        pages = self.processor.load_pdf()
        self.assertGreater(len(pages), 0, "No pages loaded from PDF")
        self.assertIn('page', pages[0], "Page metadata missing")
        self.assertIn('text', pages[0], "Text content missing")
    
    def test_chunk_documents(self):
        """Test document chunking."""
        pages = self.processor.load_pdf()
        chunks = self.processor.chunk_documents(pages)
        
        self.assertGreater(len(chunks), 0, "No chunks created")
        
        # Verify chunk structure
        chunk = chunks[0]
        self.assertIn('chunk_id', chunk)
        self.assertIn('page', chunk)
        self.assertIn('text', chunk)
        self.assertIn('source', chunk)
        
        # Verify chunk size
        self.assertLessEqual(
            len(chunk['text']),
            Config.CHUNK_SIZE + Config.CHUNK_OVERLAP,
            "Chunk size exceeds limit"
        )

class TestEmbeddingsAndRetrieval(unittest.TestCase):
    """Test embeddings and vector store."""
    
    @classmethod
    def setUpClass(cls):
        """Load vector store once for all tests."""
        cls.manager = EmbeddingsManager()
        cls.loaded = cls.manager.load_vectorstore()
    
    def test_vectorstore_loaded(self):
        """Test that vector store loads successfully."""
        self.assertTrue(self.loaded, "Failed to load vector store")
    
    def test_retrieval(self):
        """Test semantic retrieval."""
        if not self.loaded:
            self.skipTest("Vector store not loaded")
        
        retriever = Retriever(self.manager)
        results = retriever.retrieve("What is Swiggy?", top_k=3)
        
        self.assertEqual(len(results), 3, "Should retrieve 3 chunks")
        
        # Verify result structure
        result = results[0]
        self.assertIn('chunk_id', result)
        self.assertIn('page', result)
        self.assertIn('text', result)
        self.assertIn('score', result)
        
        # Verify scores are reasonable
        self.assertGreaterEqual(result['score'], 0.0)
        self.assertLessEqual(result['score'], 1.0)

class TestLLMHandler(unittest.TestCase):
    """Test LLM answer generation."""
    
    def setUp(self):
        self.llm = LLMHandler()
    
    def test_prompt_building(self):
        """Test prompt construction."""
        mock_chunks = [
            {
                'chunk_id': 'test_001',
                'page': 1,
                'text': 'Swiggy is a food delivery platform.',
                'score': 0.95
            }
        ]
        
        prompt = self.llm.build_prompt("What is Swiggy?", mock_chunks)
        
        self.assertIn("Swiggy is a food delivery platform", prompt)
        self.assertIn("test_001", prompt)
        self.assertIn("page 1", prompt.lower())
    
    def test_answer_format(self):
        """Test response formatting."""
        mock_chunks = [
            {
                'chunk_id': 'test_001',
                'page': 1,
                'text': 'Test content',
                'score': 0.95
            }
        ]
        
        response = self.llm.format_response(
            query="Test question",
            answer="Test answer",
            retrieved_chunks=mock_chunks,
            prompt_used="Test prompt"
        )
        
        self.assertIn('question', response)
        self.assertIn('answer', response)
        self.assertIn('sources', response)
        self.assertIn('llm_prompt_used', response)
        self.assertIn('warnings', response)
        
        # Verify sources format
        self.assertEqual(len(response['sources']), 1)
        source = response['sources'][0]
        self.assertIn('chunk_id', source)
        self.assertIn('page', source)
        self.assertIn('score', source)

class TestEndToEnd(unittest.TestCase):
    """End-to-end integration test."""
    
    @classmethod
    def setUpClass(cls):
        """Initialize full pipeline."""
        cls.manager = EmbeddingsManager()
        if not cls.manager.load_vectorstore():
            raise RuntimeError("Vector store not available for E2E test")
        
        cls.retriever = Retriever(cls.manager)
        cls.llm = LLMHandler()
    
    def test_full_qa_pipeline(self):
        """Test complete QA flow."""
        question = "What is Swiggy's business model?"
        
        # Step 1: Retrieve
        chunks = self.retriever.retrieve(question, top_k=5)
        self.assertGreater(len(chunks), 0, "No chunks retrieved")
        
        # Step 2: Generate answer
        answer, prompt = self.llm.generate_answer(question, chunks)
        self.assertIsNotNone(answer)
        self.assertGreater(len(answer), 0, "Empty answer generated")
        
        # Step 3: Format response
        response = self.llm.format_response(
            query=question,
            answer=answer,
            retrieved_chunks=chunks,
            prompt_used=prompt
        )
        
        # Verify complete response
        self.assertEqual(response['question'], question)
        self.assertIsNotNone(response['answer'])
        self.assertGreater(len(response['sources']), 0)

def run_tests():
    """Run all tests with verbose output."""
    print("=" * 60)
    print("Running RAG Pipeline Tests")
    print("=" * 60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestDocumentProcessing))
    suite.addTests(loader.loadTestsFromTestCase(TestEmbeddingsAndRetrieval))
    suite.addTests(loader.loadTestsFromTestCase(TestLLMHandler))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✓ All tests passed!")
    else:
        print(f"✗ {len(result.failures)} test(s) failed")
        print(f"✗ {len(result.errors)} error(s) occurred")
    print("=" * 60)
    
    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
