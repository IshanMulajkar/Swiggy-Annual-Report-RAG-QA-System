# Swiggy Annual Report RAG QA System

A Retrieval-Augmented Generation (RAG) system that answers questions using **only** the provided Swiggy Annual Report PDF. The system will not hallucinate; if the answer isn't in the document, it responds: "I don't know — not in the report."

## Dataset

- **Document Name:** Swiggy Annual Report (Latest available)  
- **Format:** PDF  
- **Source:** [Swiggy Annual Report FY 2023–24](http://swiggy.com/corporate/wp-content/uploads/2024/10/Annual-Report-FY-2023-24-1.pdf) - Shared by Ms. Megha Mohite Ma'am with me.!


## Features

- **Document Processing**: Chunks PDF with metadata (page numbers, chunk IDs)
- **Embeddings**: Uses Google Gemini embeddings with Chroma vector store
- **Semantic Retrieval**: Returns top-k relevant chunks with similarity scores
- **LLM Integration**: Uses Gemini 2.0 Flash for answer composition with citations
- **Flask API**: `/qa` endpoint for querying
- **Security**: Environment-based API key management

## Project Structure

```
swiggy-rag-qa/
├── README.md
├── requirements.txt
├── .env.example
├── config.py                    # Configuration management
├── gemini_embeddings.py        # Gemini embeddings wrapper
├── document_processor.py       # PDF loading and chunking
├── embeddings_manager.py       # Vector store management
├── retriever.py                # Semantic search
├── llm_handler.py              # Gemini LLM integration
├── app.py                      # Flask REST API
├── test_pipeline.py            # Unit tests
├── test_plan.md               # Test scenarios
├── demo_queries.sh            # Demo script
├── DEPLOYMENT.md              # Deployment guide
├── MIGRATION_FAISS.md         # FAISS migration guide
├── notebooks/
│   └── swiggy_rag_colab.ipynb
├── data/
│   └── swiggy_annual_report.pdf (place your PDF here)
└── chroma_db/                  # Created automatically
```

## Quick Start

### Prerequisites

- Python 3.8+
- Google Gemini API Key ([Get one here](https://makersuite.google.com/app/apikey))
- Swiggy Annual Report PDF

### Installation (Local)

```bash
# 1. Navigate to project directory
cd d:\Downloads\Ishan\swiggy-rag-qa

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and add: GEMINI_API_KEY=your_key_here

# 4. Place PDF in data folder
# Copy swiggy_annual_report.pdf to data/

# 5. Build vector database
python embeddings_manager.py

# 6. Run tests (optional)
python test_pipeline.py

# 7. Start Flask API
python app.py
```

Server runs at: `http://localhost:5000`

---

## API Usage

### Health Check
```bash
curl http://localhost:5000/health
```

### Ask a Question
```bash
curl -X POST http://localhost:5000/qa \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was Swiggy'\''s revenue in 2023?",
    "top_k": 5
  }'
```

### Response Format
```json
{
  "question": "What was Swiggy's revenue in 2023?",
  "answer": "According to the annual report, Swiggy's revenue in FY2023 was ₹X,XXX crores... [page 15 | chunk_0042]",
  "sources": [
    {
      "chunk_id": "chunk_0042",
      "page": 15,
      "text_snippet": "Revenue for FY2023 stood at...",
      "score": 0.9234
    }
  ],
  "llm_prompt_used": "Context: ...\n\nQuestion: ...",
  "warnings": []
}
```

### Get Statistics
```bash
curl http://localhost:5000/stats
```

---

## Google Colab Setup

1. **Upload Notebook**: Open `notebooks/swiggy_rag_colab.ipynb` in Colab
2. **Set API Key**: 
   - Go to 🔑 Secrets in left sidebar
   - Add secret: `GEMINI_API_KEY` = your_key
3. **Upload PDF**: Run cell 3 and upload your PDF
4. **Run All Cells**: Execute sequentially
5. **Test Queries**: Use interactive cells to ask questions

---

## Testing

### Run All Tests
```bash
python test_pipeline.py
```

### Run Demo Queries
```bash
# Linux/Mac
bash demo_queries.sh

# Windows (Git Bash or WSL)
sh demo_queries.sh
```

### Manual Testing
See `test_plan.md` for detailed test scenarios.

---

## Configuration

Edit `config.py` or set environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google Gemini API key | Required |
| `GEMINI_MODEL` | Gemini model name | `gemini-2.0-flash-exp` |
| `EMBEDDING_MODEL` | Embedding model | `models/text-embedding-004` |
| `CHUNK_SIZE` | Characters per chunk | 1000 |
| `CHUNK_OVERLAP` | Overlap between chunks | 200 |
| `TOP_K_RESULTS` | Chunks to retrieve | 5 |
| `LLM_TEMPERATURE` | LLM temperature | 0 |

---

## Performance Notes

### Current Setup (Chroma)
- **Best for**: <50k chunks, prototyping, single-user
- **Pros**: Easy setup, persistent storage
- **Cons**: Limited scalability

### Migration to FAISS
For production or large datasets (>50k chunks), see `MIGRATION_FAISS.md`.

---

## Troubleshooting

### "Vector store not found"
```bash
# Rebuild vector database
python embeddings_manager.py
```

### "GEMINI_API_KEY not found"
```bash
# Check .env file exists and contains key
cat .env
```

### PDF not loading
```bash
# Verify PDF path
python -c "import os; print(os.path.exists('data/swiggy_annual_report.pdf'))"
```

### Low similarity scores
- Adjust `CHUNK_SIZE` in `config.py`
- Try rephrasing your question
- Check if information exists in the PDF

---

## Security Best Practices

✅ **DO**:
- Store API keys in `.env` file
- Add `.env` to `.gitignore`
- Use environment variables in production
- Restrict API key permissions

❌ **DON'T**:
- Hardcode API keys in code
- Commit `.env` to version control
- Share API keys publicly
- Use same key for dev/prod

---

## Citation

This RAG system is designed to answer questions exclusively from the Swiggy Annual Report PDF provided by the user. All answers include page-level citations to ensure traceability.

**Source Document**: Swiggy Annual Report (provided by user)  
**Technology Stack**: Google Gemini API, Chroma DB, LangChain, Flask

---

## License

For educational and internal use only. Ensure compliance with Swiggy's terms regarding report distribution.

---

## Support

For issues or questions:
1. Check `DEPLOYMENT.md` for deployment guides
2. Review `test_plan.md` for expected behaviors
3. Run `python test_pipeline.py` to diagnose issues

**Version**: 1.0.0  
**Last Updated**: Jan 2026
