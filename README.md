# RAG Chatbot — Intelligent Document Assistant

A production-ready RAG (Retrieval-Augmented Generation) application built for AWS SageMaker environments. Compare LLM-only vs RAG-augmented answers side-by-side with full token counting, cost estimation, and source citations.

---

## Features

- **Multi-Provider LLM Support**: AWS Bedrock (Claude, Titan, Llama, Mistral), OpenAI (GPT-4o, GPT-3.5), Anthropic (Claude 3.x)
- **Flexible Document Sources**: Upload from desktop (drag & drop) or load from S3 buckets
- **Supported File Types**: PDF, DOCX, PPTX, TXT, MD, XLSX, CSV
- **FAISS Vector Store**: Local index with automatic persistence
- **Dual Answer Mode**: Compare LLM-only vs RAG-augmented responses in a split view
- **Metrics per Response**: Input tokens, output tokens, estimated cost (USD), response time
- **Source Citations**: See exactly which document chunks were used with similarity scores
- **Conversation Context**: Multi-turn memory with session management
- **Config-Driven**: Change models, chunk sizes, providers via `config/config.yaml` with no code changes

---

## Quick Start

### 1. Clone and Install

```bash
cd rag-chatbot
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your credentials
```

Open `config/config.yaml` and set your preferred LLM provider and model:

```yaml
llm:
  provider: "bedrock"   # or "openai" or "anthropic"
  bedrock:
    model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    region: "us-east-1"
```

### 3. Run

```bash
python app.py
# Open http://localhost:5000
```

---

## Configuration Reference (`config/config.yaml`)

### LLM Providers

| Provider | Example Model IDs |
|----------|------------------|
| `bedrock` | `anthropic.claude-3-sonnet-20240229-v1:0`, `amazon.titan-text-express-v1`, `meta.llama3-8b-instruct-v1:0` |
| `openai` | `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo` |
| `anthropic` | `claude-3-5-sonnet-20241022`, `claude-3-opus-20240229` |

### Embedding Models

| Provider | Model IDs |
|----------|-----------|
| `bedrock` | `amazon.titan-embed-text-v2:0`, `cohere.embed-english-v3` |
| `openai` | `text-embedding-3-small`, `text-embedding-3-large` |

### Key Parameters

```yaml
chunking:
  chunk_size: 1000      # Characters per chunk
  chunk_overlap: 200    # Overlap between adjacent chunks

retrieval:
  top_k: 5             # Number of chunks retrieved per query

s3:
  bucket_name: "my-bucket"
  documents_prefix: "rag-documents/"
```

---

## AWS SageMaker Deployment

### IAM Permissions Required

Attach to your SageMaker execution role:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": "arn:aws:bedrock:*::foundation-model/*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:ListBucket", "s3:PutObject"],
      "Resource": [
        "arn:aws:s3:::YOUR-BUCKET-NAME",
        "arn:aws:s3:::YOUR-BUCKET-NAME/*"
      ]
    }
  ]
}
```

### Run in SageMaker Notebook

```python
import subprocess
subprocess.Popen(['python', 'app.py'])

# Access via SageMaker proxy URL
from sagemaker import get_execution_role
print("App running on port 5000")
```

### Docker Build & Run

```bash
docker build -t rag-chatbot .
docker run -p 5000:5000 \
  -e AWS_DEFAULT_REGION=us-east-1 \
  -e LLM_PROVIDER=bedrock \
  rag-chatbot
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main chat UI |
| GET | `/api/config` | Current configuration |
| POST | `/api/upload` | Upload document (multipart/form-data) |
| GET | `/api/s3/list` | List S3 documents |
| POST | `/api/s3/load` | Load document from S3 `{"key": "path/file.pdf"}` |
| POST | `/api/chat` | Send question `{"question": "..."}` |
| GET | `/api/history` | Get conversation history |
| POST | `/api/history/clear` | Clear conversation history |
| POST | `/api/index/clear` | Clear FAISS vector store |
| GET | `/api/health` | Health check |

### Chat Response Format

```json
{
  "success": true,
  "question": "What is the main topic?",
  "llm_answer": "Based on my training...",
  "rag_answer": "Based on the documents...",
  "citations": [
    {
      "index": 1,
      "source": "document.pdf",
      "page": 3,
      "similarity_score": 0.8923,
      "excerpt": "The main topic covered..."
    }
  ],
  "llm_metrics": {
    "input_tokens": 150,
    "output_tokens": 200,
    "total_tokens": 350,
    "total_cost_usd": 0.004,
    "response_time_sec": 2.1
  },
  "rag_metrics": { ... }
}
```

---

## Project Structure

```
rag-chatbot/
├── app.py                    # Flask application
├── config/
│   └── config.yaml           # All configuration
├── utils/
│   ├── config_loader.py      # YAML config + env overrides
│   ├── llm_manager.py        # LLM provider abstraction
│   ├── embeddings_manager.py # Embedding model abstraction
│   ├── document_processor.py # File loading + chunking
│   ├── vector_store.py       # FAISS index management
│   └── rag_chain.py          # Q&A engine with dual-mode
├── templates/
│   └── index.html            # Chat UI
├── static/
│   ├── css/style.css
│   └── js/app.js
├── requirements.txt
├── Dockerfile
└── .env.example
```

---

## Troubleshooting

**Bedrock access denied**: Enable model access in the AWS Bedrock console under "Model access". Each model must be explicitly enabled.

**FAISS installation fails**: Use `faiss-cpu` on most systems. GPU systems can use `faiss-gpu`.

**S3 access denied**: Ensure your IAM role has `s3:GetObject` and `s3:ListBucket` permissions.

**High costs**: Reduce `top_k` in config, use a smaller/cheaper model (e.g., `claude-3-haiku`), or reduce `max_tokens`.
