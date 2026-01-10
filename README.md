# 🤖 KozoFlow AI Service

> AI-powered CV Analysis & Semantic Search

## 📁 Structure

```
src/
├── api/           # 🔵 FastAPI (routes, deps)
├── ai/            # 🤖 LLM, Embeddings, Extractors
├── db/            # 💾 PostgreSQL (Neon)
├── vector/        # 🔍 Pinecone
└── core/          # ⚙️ Config
```

## 🚀 Quick Start

```powershell
cd d:\Kozocom-Flow\kozocom-flow-ai
uv sync
uv run uvicorn src.api.main:app --reload --port 8000
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/cv/upload` | Upload PDF files |
| `POST` | `/api/v1/cv/ask` | Ask questions over CVs |
| `GET` | `/api/v1/cv/candidates` | List candidates |

## 📋 Example Usage

### Upload CVs
```bash
curl -X POST http://localhost:8000/api/v1/cv/upload \
  -F "files=@resume1.pdf" \
  -F "files=@resume2.pdf"
```

### Ask Questions
```bash
curl -X POST http://localhost:8000/api/v1/cv/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Find Python developers"}'
```

## 🔗 Docs

http://localhost:8000/docs
