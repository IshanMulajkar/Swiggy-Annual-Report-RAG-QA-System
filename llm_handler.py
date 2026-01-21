"""
LLM handler for generating answers using Google Gemini API.
Implements strict grounding to prevent hallucination.
"""
from typing import List, Dict, Tuple
import google.generativeai as genai
from config import Config

class LLMHandler:
    def __init__(self):
        """Initialize Gemini client."""
        genai.configure(api_key=Config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(Config.GEMINI_MODEL)
        self.temperature = Config.LLM_TEMPERATURE
        self.max_tokens = Config.LLM_MAX_TOKENS
        
        print(f"✓ LLM Handler initialized with Gemini model: {Config.GEMINI_MODEL}")
    
    def build_prompt(self, query: str, retrieved_chunks: List[Dict]) -> str:
        """
        Build a prompt that instructs the LLM to only use provided context.
        
        Args:
            query: User question
            retrieved_chunks: List of retrieved chunk dicts
        
        Returns:
            Formatted prompt string
        """
        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_parts.append(
                f"[Source {i} | Page {chunk['page']} | {chunk['chunk_id']}]\n"
                f"{chunk['text']}\n"
            )
        
        context = "\n".join(context_parts)
        
        prompt = f"""You are a precise assistant that answers questions ONLY using the provided context from the Swiggy Annual Report.

STRICT RULES:
1. Only use information explicitly stated in the context below
2. Do NOT use any external knowledge or make assumptions
3. If the answer is not in the context, respond EXACTLY: "{Config.ANSWER_NOT_FOUND}"
4. Provide citations in format: [page X | chunk_id]

CONTEXT FROM SWIGGY ANNUAL REPORT:
{context}

QUESTION: {query}

ANSWER FORMAT:
1. Short Answer (1-3 sentences)
2. Supporting Evidence (bullet list with citations and justification)
3. If applicable, expanded details

Now answer the question:"""
        
        return prompt
    
    def generate_answer(
        self, 
        query: str, 
        retrieved_chunks: List[Dict]
    ) -> Tuple[str, str]:
        """
        Generate answer using Gemini with retrieved context.
        
        Args:
            query: User question
            retrieved_chunks: Retrieved chunks from vector store
        
        Returns:
            Tuple of (answer, prompt_used)
        """
        # Build prompt
        prompt = self.build_prompt(query, retrieved_chunks)
        
        # Call Gemini API
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens
            )
            
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            answer = response.text.strip()
            return answer, prompt
            
        except Exception as e:
            error_msg = f"Error calling Gemini API: {str(e)}"
            print(error_msg)
            return Config.ANSWER_NOT_FOUND, prompt
    
    def format_response(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Dict],
        prompt_used: str,
        warnings: List[str] = None
    ) -> Dict:
        """
        Format the complete response in required JSON structure.
        
        Args:
            query: Original question
            answer: LLM-generated answer
            retrieved_chunks: Retrieved source chunks
            prompt_used: The prompt sent to LLM
            warnings: Any warnings (e.g., truncation)
        
        Returns:
            Formatted response dict
        """
        # Format sources with snippets
        sources = []
        for chunk in retrieved_chunks:
            # Create snippet (first 150 chars)
            snippet = chunk['text'][:150] + "..." if len(chunk['text']) > 150 else chunk['text']
            
            sources.append({
                "chunk_id": chunk['chunk_id'],
                "page": chunk['page'],
                "text_snippet": snippet,
                "score": chunk['score']
            })
        
        return {
            "question": query,
            "answer": answer,
            "sources": sources,
            "llm_prompt_used": prompt_used,
            "warnings": warnings or []
        }

# Test LLM handler
if __name__ == "__main__":
    from embeddings_manager import EmbeddingsManager
    from retriever import Retriever
    
    print("Testing Gemini LLM Handler...")
    
    # Load vector store
    manager = EmbeddingsManager()
    if not manager.load_vectorstore():
        print("Error: Vector store not found. Run embeddings_manager.py first.")
        exit(1)
    
    # Initialize components
    retriever = Retriever(manager)
    llm_handler = LLMHandler()
    
    # Test query
    test_query = "What is Swiggy's mission?"
    print(f"\nQuery: {test_query}")
    
    # Retrieve context
    chunks = retriever.retrieve(test_query, top_k=3)
    print(f"Retrieved {len(chunks)} chunks")
    
    # Generate answer
    answer, prompt = llm_handler.generate_answer(test_query, chunks)
    
    # Format response
    response = llm_handler.format_response(
        query=test_query,
        answer=answer,
        retrieved_chunks=chunks,
        prompt_used=prompt
    )
    
    print("\n" + "="*60)
    print("RESPONSE:")
    print("="*60)
    print(f"Answer: {response['answer']}")
    print(f"\nSources: {len(response['sources'])} chunks")
    for src in response['sources']:
        print(f"  - Page {src['page']}, Score: {src['score']}")
