# KozoFlow AI Service - Technical Documentation

> **Version:** 0.1.0  
> **Last Updated:** January 2026  
> **Document Type:** Technical Specification

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [APIs & Integrations](#2-apis--integrations)
3. [AI Models & Algorithms](#3-ai-models--algorithms)
4. [Dataset](#4-dataset)
5. [Evaluation](#5-evaluation)
6. [Security & Ethics](#6-security--ethics)
7. [Performance Metrics](#7-performance-metrics)
8. [Limitations & Future Work](#8-limitations--future-work)

---

## 1. System Architecture

### 1.1 High-Level Overview

KozoFlow AI is an **AI-powered CV Analysis & Semantic Search** platform designed for HR recruitment workflows. The system processes PDF resumes, extracts structured data using LLMs, stores information in a relational database, and enables semantic search via vector embeddings.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           KozoFlow AI Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐      ┌─────────────┐      ┌─────────────────────────┐    │
│   │   Client    │──────▶   FastAPI   │──────▶   LangGraph Chat Agent  │    │
│   │  (Browser)  │      │   Gateway   │      │   (ReAct Pattern)       │    │
│   └─────────────┘      └──────┬──────┘      └───────────┬─────────────┘    │
│                               │                         │                   │
│         ┌─────────────────────┼─────────────────────────┤                   │
│         ▼                     ▼                         ▼                   │
│   ┌───────────┐      ┌───────────────┐      ┌───────────────────┐          │
│   │ CV Upload │      │   PostgreSQL  │      │     Pinecone      │          │
│   │ Pipeline  │      │   (Neon DB)   │      │  (Vector Store)   │          │
│   └─────┬─────┘      └───────────────┘      └───────────────────┘          │
│         │                                                                   │
│   ┌─────▼─────────────────────────────────────────┐                        │
│   │              AI Processing Layer              │                        │
│   │  ┌─────────┐  ┌─────────────┐  ┌───────────┐ │                        │
│   │  │   PDF   │  │     LLM     │  │  Gemini   │ │                        │
│   │  │ Parser  │──▶  Extractor  │──▶ Embedder  │ │                        │
│   │  │(PyPDF)  │  │(Gemini/Ollama)│ │ (3072d)   │ │                        │
│   │  └─────────┘  └─────────────┘  └───────────┘ │                        │
│   └───────────────────────────────────────────────┘                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Component Breakdown

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **API Gateway** | FastAPI | REST API, request handling, CORS |
| **Chat Agent** | LangGraph + LangChain | ReAct-pattern conversational AI |
| **CV Pipeline** | Async Python | Batch processing, parallel extraction |
| **LLM Service** | Gemini 2.0 Flash / Ollama | Text generation, CV extraction |
| **Embedding Service** | Gemini Embedding | 3072-dimensional semantic vectors |
| **Vector Store** | Pinecone | Serverless vector similarity search |
| **Database** | PostgreSQL (Neon) | Structured data storage |
| **ORM** | SQLAlchemy 2.0 | Async database operations |

### 1.3 Data Flow Diagram

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        CV Processing Pipeline                            │
└──────────────────────────────────────────────────────────────────────────┘

  PDF Files                                                    Vector Store
     │                                                              │
     ▼                                                              │
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐       │
│  PyPDF   │───▶│   LLM    │───▶│   DB     │───▶│ Gemini   │───────┘
│  Parser  │    │ Extract  │    │  Save    │    │ Embed    │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
     │               │               │               │
     │          JSON Schema     Normalized      3072-dim
   Text         Extraction       Tables         Vector
```

### 1.4 CV Processing Pipeline (Sequence Diagram)

![CV Processing Pipeline](docs/images/cv-pipeline.png)

*Figure 1: CV Processing Pipeline - Shows the complete flow from PDF upload to vector storage*

### 1.5 Directory Structure

```
src/
├── api/           # FastAPI routes, dependencies
│   ├── routes/    # cv.py, jobs.py, chat.py
│   └── deps.py    # Dependency injection
├── ai/            # AI/ML components
│   ├── chat/      # LangGraph agent (graph.py, nodes.py, tools.py)
│   ├── embeddings/# Gemini embeddings
│   ├── llm/       # LLM clients (Gemini/Ollama)
│   ├── pipeline/  # CV batch processing
│   └── services/  # CV extraction, HR scoring
├── db/            # Database layer
│   ├── models/    # SQLAlchemy models
│   └── repositories/ # Data access layer
├── vector/        # Pinecone integration
└── core/          # Configuration
```

---

## 2. APIs & Integrations

### 2.1 REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/cv/upload` | Upload multiple PDF CVs |
| `GET` | `/api/v1/cv/candidates` | List all candidates |
| `GET` | `/api/v1/cv/candidates/{id}` | Get candidate details |
| `POST` | `/api/v1/cv/filter` | Filter candidates by job requirements |
| `POST` | `/api/v1/chat/query` | Smart chat with validation |
| `POST` | `/api/v1/jobs` | Create job description |
| `GET` | `/api/v1/jobs` | List job descriptions |
| `GET` | `/api/v1/jobs/{id}` | Get job details |
| `PUT` | `/api/v1/jobs/{id}` | Update job description |
| `DELETE` | `/api/v1/jobs/{id}` | Delete job description |

### 2.2 API Request/Response Examples

#### Upload CVs
```bash
POST /api/v1/cv/upload
Content-Type: multipart/form-data

# Request
files: [resume1.pdf, resume2.pdf]

# Response (200 OK)
{
  "uploaded": 2,
  "failed": 0,
  "results": [
    {"filename": "resume1.pdf", "success": true, "candidate_id": 15},
    {"filename": "resume2.pdf", "success": true, "candidate_id": 16}
  ]
}
```

#### Smart Chat Query
```bash
POST /api/v1/chat/query
Content-Type: application/json

# Request
{
  "message": "Find Python developers with 5+ years experience",
  "conversation_id": null
}

# Response (200 OK)
{
  "message": "Found 3 candidates with Python and 5+ years experience...",
  "data": {"results": [...]},
  "sources": ["search_by_skill", "get_experience_stats"],
  "validation": {"valid": true, "retries": 0}
}
```

### 2.3 External Integrations

| Service | Purpose | Authentication |
|---------|---------|----------------|
| **Google Gemini** | LLM & Embeddings | API Key (`GEMINI_API_KEY`) |
| **Ollama** (optional) | Local LLM | Base URL (`OLLAMA_BASE_URL`) |
| **Pinecone** | Vector database | API Key (`PINECONE_API_KEY`) |
| **Neon PostgreSQL** | Cloud database | Connection URL (`DATABASE_URL`) |

### 2.4 Configuration Variables

```env
# LLM Provider: "gemini" or "ollama"
LLM_PROVIDER=gemini

# Gemini Configuration
GEMINI_API_KEY=your-api-key
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBED_MODEL=models/gemini-embedding-exp-03-07

# Ollama Configuration (alternative)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=gemma3:4b

# Database
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/kozoflow

# Vector Store
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=kozoflow-cv
```

---

## 3. AI Models & Algorithms

### 3.1 Models Used

| Model | Type | Dimension | Use Case |
|-------|------|-----------|----------|
| **Gemini 2.0 Flash** | LLM | - | CV extraction, chat responses |
| **Gemini Embedding Exp** | Embedding | 3072 | Semantic similarity search |
| **Gemma 3 4B** (Ollama) | LLM | - | Local alternative for extraction |

### 3.2 LangGraph Chat Agent

The chat system uses a **ReAct (Reasoning + Acting) pattern** with the following workflow:

```
┌─────────────────────────────────────────────────────────────┐
│                  LangGraph Agent Workflow                   │
└─────────────────────────────────────────────────────────────┘

      ┌──────┐     ┌──────────┐     ┌────────┐     ┌──────────┐
      │ Plan │────▶│ Execute  │────▶│ Answer │────▶│ Validate │
      └──────┘     └──────────┘     └────────┘     └────┬─────┘
         ▲                                              │
         │              ┌──────────────────────────────┐│
         └──────────────│ Retry if validation fails   │◀┘
                        └──────────────────────────────┘
```

#### Chatbot Pipeline (Sequence Diagram)

![Chatbot Pipeline](docs/images/chatbot-pipeline.png)

*Figure 2: Chatbot Pipeline - LangGraph agent with ReAct pattern, validation, and retry logic*

**Agent Tools:**

| Tool | Function |
|------|----------|
| `get_candidate_count` | Return total candidates |
| `get_all_candidates` | List candidates with details |
| `search_by_name` | Search by candidate name |
| `search_by_skill` | Filter by specific skill |
| `get_experience_stats` | Calculate experience statistics |
| `get_top_skills` | Rank most common skills |
| `semantic_search` | Vector similarity search |
| `get_candidate_detail` | Full candidate profile |
| `execute_code_review_sql` | SQL queries on review DB |

### 3.3 CV Extraction Algorithm

The CV extraction uses a **zero-shot JSON extraction** approach:

1. **PDF Parsing:** PyPDF library extracts raw text
2. **LLM Extraction:** Structured prompt with JSON schema
3. **Validation:** Parse and validate extracted JSON
4. **Normalization:** Map to database schema

**Extraction Schema:**
```json
{
  "profile": {
    "name": "string",
    "email": "string",
    "current_role": "string",
    "years_experience": "number",
    "seniority_level": "junior|mid|senior|lead"
  },
  "skills": [{"category": "string", "name": "string", "proficiency": "string"}],
  "experiences": [{"company": "string", "role": "string", "duration_months": "number"}],
  "education": [{"degree": "string", "institution": "string"}],
  "red_flags": [{"type": "string", "severity": "low|medium|high", "evidence": "string"}]
}
```

### 3.4 HR Scoring Algorithm

The scoring engine evaluates candidates against job requirements:

| Component | Weight | Description |
|-----------|--------|-------------|
| **Skill Match** | 35% | Coverage of required vs nice-to-have skills |
| **Experience Relevance** | 25% | Years experience vs job requirements |
| **Role Similarity** | 25% | Semantic similarity of past/target roles |
| **Domain Match** | 15% | Industry/domain alignment |

**Red Flag Detection:**
- **Job Hopping:** Multiple jobs < 12 months
- **Experience Gaps:** Unexplained gaps > 6 months
- **Skill Mismatch:** Claims without evidence
- **Seniority Mismatch:** Title vs experience conflict
- **Vague CV:** Missing dates, generic descriptions

#### HR Scoring Pipeline (Flow Diagram)

![HR Scoring Pipeline](docs/images/hr-scoring.png)

*Figure 3: HR Scoring Pipeline - Weighted scoring with red flag penalties*

---

## 4. Dataset

### 4.1 Data Sources

| Source | Type | Description |
|--------|------|-------------|
| **User Uploads** | PDF | Resume/CV documents uploaded via API |
| **Extracted Data** | JSON | LLM-extracted structured information |
| **Job Descriptions** | User Input | HR-defined job requirements |

### 4.2 Database Schema

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Entity Relationship Diagram                       │
└─────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐       ┌───────────────┐       ┌─────────────────┐
  │  candidates  │───────│    skills     │       │ job_descriptions│
  │──────────────│1     N│───────────────│       │─────────────────│
  │ id           │───────│ candidate_id  │       │ id              │
  │ name         │       │ name          │       │ title           │
  │ email        │       │ category      │       │ required_skills │
  │ current_role │       │ proficiency   │       │ min_years_exp   │
  │ years_exp    │       └───────────────┘       └─────────────────┘
  │ summary      │
  │ vector_id    │       ┌───────────────┐
  └──────┬───────┘       │  experiences  │
         │1             N│───────────────│
         └───────────────│ candidate_id  │
                         │ company       │
         ┌───────────────│ role          │
         │               │ start_date    │
         │               └───────────────┘
         │
         │               ┌───────────────┐
         │              N│  education    │
         └───────────────│───────────────│
                         │ candidate_id  │
                         │ degree        │
                         │ institution   │
                         └───────────────┘
```

### 4.3 Vector Index

| Parameter | Value |
|-----------|-------|
| **Index Name** | `kozoflow-cv` |
| **Dimension** | 3072 |
| **Metric** | Cosine Similarity |
| **Cloud Provider** | AWS (us-east-1) |
| **Storage** | Pinecone Serverless |

**Metadata Stored:**
```json
{
  "candidate_id": 123,
  "name": "John Doe",
  "skills": ["Python", "React", "AWS"]
}
```

---

## 5. Evaluation

### 5.1 RAGAS Framework

The system uses **RAGAS (Retrieval Augmented Generation Assessment)** for evaluation:

| Metric | Description | Target |
|--------|-------------|--------|
| **Faithfulness** | Is answer grounded in retrieved data? | > 0.9 |
| **Answer Relevancy** | Does answer address the question? | > 0.85 |
| **Context Precision** | Are retrieved contexts relevant? | > 0.8 |

### 5.2 Test Categories

**Candidate Queries:**
```python
# Example test cases
"How many candidates do we have?" → Expected: count from database
"Who has Python skills?" → Expected: list of matching candidates
"What is the average years of experience?" → Expected: calculated statistic
```

**Code Review Queries:**
```python
"How many code reviews do we have?" → Expected: SQL count result
"Who has the most code reviews?" → Expected: aggregated ranking
```

### 5.3 Validation Mechanism

The LangGraph agent includes **self-correction**:

1. **Answer Generation:** LLM produces response from tool results
2. **Validation Check:** Verify answer matches retrieved data
3. **Retry Logic:** If validation fails, retry with corrected approach
4. **Max Retries:** 2 attempts before returning error

---

## 6. Security & Ethics

### 6.1 Data Protection

| Measure | Implementation |
|---------|----------------|
| **Environment Variables** | Secrets stored in `.env`, never committed |
| **HTTPS/TLS** | Required for production deployment |
| **Input Validation** | Pydantic schemas for all API inputs |
| **SQL Injection Prevention** | SQLAlchemy ORM with parameterized queries |

### 6.2 PII Handling

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        PII Data Flow                                     │
└─────────────────────────────────────────────────────────────────────────┘

  ┌───────────────┐      ┌───────────────┐      ┌───────────────┐
  │ Raw CV (PDF)  │─────▶│  Extracted    │─────▶│   Database    │
  │               │      │  Structured   │      │  (PostgreSQL) │
  └───────────────┘      │  Data         │      └───────────────┘
                         └───────────────┘              │
                                                        ▼
                         ┌─────────────────────────────────────────┐
                         │ PII Fields Stored:                      │
                         │ • Name, Email, Phone                    │
                         │ • Location, Social Links                │
                         │ • Work History, Education               │
                         └─────────────────────────────────────────┘
```

### 6.3 Security Best Practices

- **No Raw CVs in Logs:** Only candidate IDs logged
- **Rate Limiting:** API rate limits prevent abuse
- **Access Control:** API endpoints require authentication (configurable)
- **Data Retention:** Candidates can be deleted via API
- **Audit Trail:** Timestamps on all database records

### 6.4 Ethical AI Considerations

| Concern | Mitigation |
|---------|------------|
| **Bias in Hiring** | Scoring based on skills/experience, not demographics |
| **Transparency** | Score breakdown explains all factors |
| **Red Flag Detection** | Objective criteria (job hopping, gaps) |
| **Human Oversight** | AI provides recommendations, humans decide |

---

## 7. Performance Metrics

### 7.1 Processing Speed

| Operation | Target | Notes |
|-----------|--------|-------|
| **PDF Parsing** | < 1s per file | PyPDF extraction |
| **LLM Extraction** | 2-5s per CV | Gemini 2.0 Flash |
| **Embedding Generation** | < 500ms | Gemini Embedding |
| **Vector Upsert** | < 200ms | Pinecone serverless |
| **Chat Response** | < 3s end-to-end | Including validation |

### 7.2 Throughput

| Metric | Value |
|--------|-------|
| **Concurrent CV Processing** | 5 parallel (configurable) |
| **LLM Batch Size** | 5 CVs per batch |
| **Vector Batch Size** | 20 vectors per upsert |
| **API Rate Limit** | Depends on Gemini tier |

### 7.3 Accuracy

| Metric | Expected |
|--------|----------|
| **CV Field Extraction** | ~95% accuracy (name, email, skills) |
| **Skill Detection** | ~90% recall |
| **Semantic Search** | Cosine similarity > 0.7 for relevant matches |
| **HR Scoring** | Validated against manual HR review |

### 7.4 System Requirements

```yaml
# Minimum Requirements
Python: 3.11+
PostgreSQL: 14+
Memory: 2GB RAM
Storage: 1GB (excludes database)

# Recommended (Production)
CPU: 4 cores
Memory: 8GB RAM
Database: Neon Serverless (auto-scaling)
Vector DB: Pinecone Serverless
```

---

## 8. Limitations & Future Work

### 8.1 Current Limitations

| Limitation | Impact | Severity |
|------------|--------|----------|
| **PDF-Only Support** | Cannot process DOCX, HTML resumes | Medium |
| **English Focus** | Extraction optimized for English CVs | Medium |
| **Rate Limits** | Gemini API quotas limit throughput | High |
| **No Real-Time Sync** | Vector index not auto-updated on DB changes | Low |
| **Single-Tenant** | No multi-organization isolation | Medium |

### 8.2 Known Issues

1. **Complex PDF Layouts:** Tables and multi-column formats may extract poorly
2. **Handwritten CVs:** OCR not supported
3. **Large Files:** PDFs > 10 pages may timeout
4. **Ollama Latency:** Local LLM significantly slower than Gemini

### 8.3 Future Improvements

| Enhancement | Priority | Description |
|-------------|----------|-------------|
| **DOCX Support** | High | Add Word document parsing |
| **Multi-Language** | High | Support Vietnamese, Japanese CVs |
| **Real-Time Sync** | Medium | WebSocket updates for vector index |
| **Batch Scoring** | Medium | Score all candidates against new job |
| **Resume Builder** | Low | Generate CVs from structured data |
| **Interview Scheduler** | Low | Integration with calendar APIs |

### 8.4 Scalability Roadmap

```
Phase 1 (Current)          Phase 2 (Q2 2026)         Phase 3 (Q4 2026)
─────────────────          ─────────────────         ─────────────────
• Single instance          • Kubernetes deploy       • Multi-region
• Pinecone serverless      • Redis caching           • Dedicated Pinecone
• Neon PostgreSQL          • Read replicas           • Data partitioning
• 100 CVs/hour             • 1000 CVs/hour           • 10000 CVs/hour
```

---

## Appendix A: Quick Start

```powershell
# Clone and setup
cd d:\Kozocom-Flow\kozocom-flow-ai
uv sync

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Run migrations
uv run alembic upgrade head

# Start server
uv run uvicorn src.api.main:app --reload --port 8000

# Access API docs
# http://localhost:8000/docs
```

---

## Appendix B: API Reference

Full OpenAPI documentation available at: `http://localhost:8000/docs`

---

*Document generated for KozoFlow AI Service v0.1.0*
