# 🤖 KozoFlow AI Service

> AI-powered CV Analysis, HR Scoring & Semantic Search for Recruitment

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-ReAct-orange.svg)](https://langchain.com)

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **CV Upload** | Batch PDF processing with parallel extraction |
| 🧠 **AI Extraction** | LLM-powered structured data extraction (Gemini/Ollama) |
| 💬 **Smart Chat** | LangGraph agent with validation & self-correction |
| 📊 **HR Scoring** | Weighted candidate scoring with red flag detection |
| 🔍 **Semantic Search** | Vector similarity search via Pinecone |

## 🚀 Quick Start

```bash
# Install & Run
uv sync
uv run uvicorn src.api.main:app --reload --port 8000

# Open API Docs
# http://localhost:8000/docs
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/cv/upload` | Upload PDF CVs |
| `GET` | `/api/v1/cv/candidates` | List candidates |
| `POST` | `/api/v1/cv/filter` | Filter by job requirements |
| `POST` | `/api/v1/chat/query` | Smart chat with AI |
| `POST` | `/api/v1/jobs` | Create job description |

## 🏗️ Architecture

```
Client → FastAPI → LangGraph Agent → Tools
                        ↓
         ┌──────────────┼──────────────┐
         ↓              ↓              ↓
    PostgreSQL     Pinecone      Gemini LLM
    (Candidates)   (Vectors)     (Extraction)
```

## 📁 Project Structure

```
src/
├── api/        # FastAPI routes & dependencies
├── ai/         # LLM, embeddings, chat agent, scoring
├── db/         # PostgreSQL models & repositories
├── vector/     # Pinecone vector store
└── core/       # Configuration
```

## ⚙️ Configuration

Create a `.env` file in the project root:

```env
# App
DEBUG=false
LOG_LEVEL=INFO

# Server
HOST=0.0.0.0
PORT=8000

# LLM Provider: "gemini" or "ollama"
LLM_PROVIDER=gemini

# Gemini (for LLM and embeddings)
GEMINI_API_KEY=your-gemini-api-key
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBED_MODEL=models/gemini-embedding-exp-03-07

# Ollama (alternative local LLM)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=gemma3:4b
OLLAMA_EMBED_MODEL=llama3.1

# Database (PostgreSQL)
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5432/kozoflow

# Pinecone (Vector Store)
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=kozoflow-cv
```

## 🧪 Testing

```bash
# Run RAGAS evaluation tests (uses Gemini)
uv run pytest tests/test_ragas.py -v -s
```

## 📖 Documentation

- **API Docs:** http://localhost:8000/docs
- **Technical Docs:** [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)