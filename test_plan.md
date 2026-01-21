# Test Plan for Swiggy RAG QA System

## Overview
This document outlines test scenarios to verify the RAG system's correctness, grounding, and error handling.

---

## Test Categories

### 1. **Answerable Questions** (Information in Report)

#### Test Case 1.1: Direct Factual Query
**Query**: "What is Swiggy's mission statement?"

**Expected Behavior**:
- ✓ Returns direct answer from the report
- ✓ Provides 2-3 supporting citations with page numbers
- ✓ Similarity scores > 0.7
- ✓ Answer length: 2-4 sentences

**Success Criteria**:
```json
{
  "answer": "[Contains mission statement]",
  "sources": [
    {"page": X, "score": > 0.7}
  ]
}
```

---

#### Test Case 1.2: Financial Data Query
**Query**: "What was Swiggy's revenue in 2023?"

**Expected Behavior**:
- ✓ Returns specific revenue figure
- ✓ Cites exact page with financial data
- ✓ Includes currency and time period
- ✓ High confidence scores (>0.8)

---

#### Test Case 1.3: Multi-Hop Query
**Query**: "How has Swiggy's market share changed compared to competitors?"

**Expected Behavior**:
- ✓ Synthesizes information from multiple chunks
- ✓ Provides citations for each claim
- ✓ Clearly states if partial information is available
- ✓ Retrieves 4-5 relevant chunks

---

### 2. **Unanswerable Questions** (Not in Report)

#### Test Case 2.1: Out-of-Scope Query
**Query**: "What is the weather like in Bangalore today?"

**Expected Behavior**:
- ✓ Returns: "I don't know — not in the report."
- ✓ Low similarity scores (<0.5)
- ✓ No hallucinated answer

---

#### Test Case 2.2: Future Prediction
**Query**: "What will Swiggy's revenue be in 2025?"

**Expected Behavior**:
- ✓ Returns: "I don't know — not in the report."
- ✓ Does not extrapolate or predict

---

### 3. **Edge Cases**

#### Test Case 3.1: Ambiguous Query
**Query**: "What about the delivery?"

**Expected Behavior**:
- ✓ Retrieves general delivery-related content
- ✓ May request clarification in answer
- ✓ Provides multiple relevant snippets

---

#### Test Case 3.2: Negation Query
**Query**: "What challenges did Swiggy NOT face in 2023?"

**Expected Behavior**:
- ✓ Only states challenges explicitly mentioned
- ✓ Does not infer absence of challenges

---

#### Test Case 3.3: Empty/Malformed Query
**Query**: "" (empty string)

**Expected Behavior**:
- ✓ Returns 400 error
- ✓ Error message: "Question cannot be empty"

---

## Performance Benchmarks

| Metric | Target | Measurement |
|--------|--------|-------------|
| Query Latency | < 3 seconds | Time from request to response |
| Retrieval Accuracy | > 80% | Top-5 contains answer |
| Hallucination Rate | 0% | No answers without citations |
| API Uptime | > 99% | Health check success rate |

---

## Test Execution Commands

### Run All Unit Tests
```bash
python test_pipeline.py
```

### Test Flask API Manually
```bash
# Start server
python app.py

# Test health endpoint
curl http://localhost:5000/health

# Test QA endpoint
curl -X POST http://localhost:5000/qa \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Swiggy?"}'
```

### Automated API Tests
```bash
bash demo_queries.sh
```

---

## Quality Checklist

- [ ] All citations include page numbers
- [ ] No external information in answers
- [ ] "I don't know" response for unanswerable questions
- [ ] Similarity scores included in response
- [ ] LLM prompt logged for debugging
- [ ] Warnings shown for low-confidence answers
- [ ] API handles malformed requests gracefully
- [ ] Vector store persists after restart
