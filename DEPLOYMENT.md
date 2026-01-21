# Deployment Guide

This guide covers deploying the Swiggy RAG QA system to various environments.

---

## Table of Contents

1. [Local Development](#local-development)
2. [Google Cloud Run](#google-cloud-run)
3. [Docker Deployment](#docker-deployment)
4. [AWS Lambda](#aws-lambda)
5. [Production Checklist](#production-checklist)

---

## Local Development

### Standard Setup
```bash
# 1. Clone repository
cd d:\Downloads\Ishan\swiggy-rag-qa

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your GEMINI_API_KEY

# 5. Build vector database
python embeddings_manager.py

# 6. Start server
python app.py
```

Access at: `http://localhost:5000`

---

## Docker Deployment

### Create Dockerfile

Create `Dockerfile` in project root:

```dockerfile
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose port
EXPOSE 5000

# Set environment variables
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=5000

# Run application
CMD ["python", "app.py"]
```

### Build and Run

```bash
# Build image
docker build -t swiggy-rag-qa .

# Run container
docker run -d \
  -p 5000:5000 \
  -e GEMINI_API_KEY=your_key_here \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/chroma_db:/app/chroma_db \
  --name swiggy-rag \
  swiggy-rag-qa

# Check logs
docker logs -f swiggy-rag

# Stop container
docker stop swiggy-rag
```

### Docker Compose

Create `docker-compose.yml`:

```yaml
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\docker-compose.yml
version: '3.8'

services:
  swiggy-rag:
    build: .
    ports:
      - "5000:5000"
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY}
    volumes:
      - ./data:/app/data
      - ./chroma_db:/app/chroma_db
    restart: unless-stopped
```

Run with:
```bash
docker-compose up -d
```

---

## Google Cloud Run

### Prerequisites
- Google Cloud account
- gcloud CLI installed

### Deploy Steps

```bash
# 1. Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# 2. Build container
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/swiggy-rag-qa

# 3. Deploy to Cloud Run
gcloud run deploy swiggy-rag-qa \
  --image gcr.io/YOUR_PROJECT_ID/swiggy-rag-qa \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_API_KEY=your_key_here \
  --memory 2Gi \
  --timeout 300

# 4. Get service URL
gcloud run services describe swiggy-rag-qa --region us-central1
```

### Persistent Storage

Use Google Cloud Storage for vector DB:

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\cloud_storage_adapter.py
from google.cloud import storage
import os

def download_chroma_db():
    """Download vector DB from Cloud Storage on startup."""
    client = storage.Client()
    bucket = client.bucket('your-bucket-name')
    
    # Download chroma_db folder
    blobs = bucket.list_blobs(prefix='chroma_db/')
    for blob in blobs:
        local_path = blob.name
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
    
    print("✓ Vector DB downloaded from Cloud Storage")
```

---

## AWS Lambda

### Limitations
- 15-minute timeout (sufficient for most queries)
- 10GB memory max
- Use S3 for vector DB storage

### Setup

1. **Create Lambda function** (Python 3.10)
2. **Increase timeout**: 5 minutes
3. **Increase memory**: 2GB
4. **Add layer** for dependencies

```bash
# Package dependencies
pip install -r requirements.txt -t ./lambda_package
cd lambda_package
zip -r ../deployment_package.zip .
cd ..
zip -g deployment_package.zip *.py
```

3. **Lambda handler**:

```python
# filepath: d:\Downloads\Ishan\swiggy-rag-qa\lambda_handler.py
import json
from embeddings_manager import EmbeddingsManager
from retriever import Retriever
from llm_handler import LLMHandler

# Initialize once (cold start)
manager = EmbeddingsManager()
manager.load_vectorstore()
retriever = Retriever(manager)
llm_handler = LLMHandler()

def lambda_handler(event, context):
    """AWS Lambda handler."""
    try:
        body = json.loads(event['body'])
        question = body['question']
        top_k = body.get('top_k', 5)
        
        # Retrieve and generate answer
        chunks = retriever.retrieve(question, top_k)
        answer, prompt = llm_handler.generate_answer(question, chunks)
        
        response = llm_handler.format_response(
            query=question,
            answer=answer,
            retrieved_chunks=chunks,
            prompt_used=prompt
        )
        
        return {
            'statusCode': 200,
            'body': json.dumps(response)
        }
        
    except Exception as e:
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
```

---

## Production Checklist

### Security
- [ ] API keys stored in secrets manager (AWS Secrets Manager, GCP Secret Manager)
- [ ] HTTPS enforced (use reverse proxy or cloud load balancer)
- [ ] Rate limiting enabled
- [ ] Input validation and sanitization
- [ ] CORS configured appropriately

### Performance
- [ ] Vector DB preloaded (not built on each request)
- [ ] Connection pooling for database
- [ ] Caching for frequent queries
- [ ] Monitoring and logging enabled
- [ ] Auto-scaling configured

### Reliability
- [ ] Health check endpoint responding
- [ ] Error handling for all endpoints
- [ ] Graceful degradation on API failures
- [ ] Backup strategy for vector DB
- [ ] Disaster recovery plan

### Monitoring
```python
# Add to app.py
import logging
from flask import request
import time

@app.before_request
def log_request():
    request.start_time = time.time()

@app.after_request
def log_response(response):
    duration = time.time() - request.start_time
    logging.info(f"{request.method} {request.path} - {response.status_code} - {duration:.2f}s")
    return response
```

### Environment Variables

Production `.env`:
```bash
GEMINI_API_KEY=prod_key_here
FLASK_DEBUG=False
FLASK_HOST=0.0.0.0
FLASK_PORT=8080
CHROMA_PERSIST_DIR=/mnt/vector_db
LOG_LEVEL=INFO
```

---

## Cost Optimization

### Gemini API
- Use `gemini-2.0-flash-exp` (faster, cheaper)
- Cache embeddings (don't recompute)
- Batch embed operations

### Infrastructure
- Use spot instances for non-critical workloads
- Auto-scale based on traffic
- Use CDN for static assets

### Estimated Costs (monthly)

| Component | Usage | Cost |
|-----------|-------|------|
| Gemini API (embeddings) | 1M tokens | ~$0.10 |
| Gemini API (generation) | 100k tokens | ~$0.50 |
| Cloud Run (1 vCPU, 2GB) | 100 hours | ~$5 |
| Storage (vector DB) | 1GB | ~$0.02 |
| **Total** | | **~$5.62** |

---

## Rollback Plan

```bash
# Docker
docker tag swiggy-rag-qa:latest swiggy-rag-qa:backup
docker pull swiggy-rag-qa:previous-version
docker run swiggy-rag-qa:previous-version

# Cloud Run
gcloud run services update-traffic swiggy-rag-qa \
  --to-revisions=REVISION_NAME=100
```

---

## Support Contacts

- **Technical Issues**: Check logs first
- **API Errors**: Verify Gemini API key validity
- **Performance**: Review monitoring dashboard
