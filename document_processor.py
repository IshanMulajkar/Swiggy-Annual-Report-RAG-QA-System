"""
Document processing module: Load PDF, split into chunks with metadata.
"""
import os
from typing import List, Dict
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import Config

class DocumentProcessor:
    def __init__(self, pdf_path: str = Config.PDF_PATH):
        self.pdf_path = pdf_path
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self) -> List[Dict[str, any]]:
        """
        Load PDF and extract text with page metadata.
        
        Returns:
            List of dicts: [{"page": int, "text": str, "source": str}, ...]
        """
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        
        pages_data = []
        reader = PdfReader(self.pdf_path)
        
        print(f"Loading PDF: {self.pdf_path}")
        print(f"Total pages: {len(reader.pages)}")
        
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():  # Only add non-empty pages
                pages_data.append({
                    "page": page_num,
                    "text": text,
                    "source": os.path.basename(self.pdf_path)
                })
        
        print(f"Extracted text from {len(pages_data)} pages")
        return pages_data
    
    def chunk_documents(self, pages_data: List[Dict]) -> List[Dict[str, any]]:
        """
        Split page text into chunks with metadata.
        
        Args:
            pages_data: Output from load_pdf()
        
        Returns:
            List of chunks: [{"chunk_id": str, "page": int, "text": str, 
                              "source": str, "chunk_index": int}, ...]
        """
        all_chunks = []
        chunk_counter = 0
        
        for page_data in pages_data:
            page_num = page_data["page"]
            text = page_data["text"]
            source = page_data["source"]
            
            # Split text into chunks
            chunks = self.text_splitter.split_text(text)
            
            for idx, chunk_text in enumerate(chunks):
                all_chunks.append({
                    "chunk_id": f"chunk_{chunk_counter:04d}",
                    "page": page_num,
                    "text": chunk_text,
                    "source": source,
                    "chunk_index": idx  # Index within the page
                })
                chunk_counter += 1
        
        print(f"Created {len(all_chunks)} chunks")
        return all_chunks
    
    def process(self) -> List[Dict[str, any]]:
        """
        Complete pipeline: load PDF → chunk documents.
        
        Returns:
            List of chunks with metadata
        """
        pages = self.load_pdf()
        chunks = self.chunk_documents(pages)
        return chunks

# CLI usage for testing
if __name__ == "__main__":
    processor = DocumentProcessor()
    chunks = processor.process()
    
    print("\n--- Sample Chunk ---")
    if chunks:
        sample = chunks[0]
        print(f"Chunk ID: {sample['chunk_id']}")
        print(f"Page: {sample['page']}")
        print(f"Text (first 200 chars): {sample['text'][:200]}...")
    
    print(f"\nTotal chunks: {len(chunks)}")
