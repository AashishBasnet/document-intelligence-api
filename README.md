# Document Intelligence API

A backend application that provides document ingestion, semantic search, conversational Retrieval-Augmented Generation (RAG), and AI-assisted interview scheduling.

Built with **FastAPI, PostgreSQL, Qdrant, Redis, Sentence Transformers, and Groq**.

## Features

### 1. Document Ingestion
- Upload PDF and TXT documents through a REST API.
- Extract text from PDF files using PyMuPDF.
- Support two chunking strategies:
  - **Fixed-size chunking:** Splits text into token-based chunks with configurable overlap.
  - **Recursive chunking:** Splits text using progressively smaller text separators.
- Generate semantic embeddings using Sentence Transformers.
- Store document vectors in Qdrant.
- Persist document metadata in PostgreSQL.

### 2. Conversational RAG
- Perform semantic search over ingested documents.
- Generate context-aware answers using retrieved document chunks.
- Maintain multi-turn conversation history using Redis.
- Return retrieved document sources with answers.
- Implement a custom RAG pipeline without relying on prebuilt RetrievalQAChain abstractions.

### 3. AI-Assisted Interview Booking
- Detect interview scheduling requests through natural-language conversations.
- Collect candidate name, email, date, and time.
- Handle missing information and scheduling corrections.
- Request confirmation before creating a booking.
- Persist confirmed interview bookings in PostgreSQL.
- Maintain temporary booking conversation state using Redis.

## Technology Stack

| Component | Technology |
|---|---|
| Backend framework | FastAPI |
| Programming language | Python 3.12 |
| Relational database | PostgreSQL |
| Vector database | Qdrant |
| Conversation memory | Redis |
| ORM | SQLAlchemy |
| Database migrations | Alembic |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Text extraction | PyMuPDF |
| Chunking | tiktoken |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-20b` |
| Testing | pytest |
| Package management | uv |
| Containerization | Docker Compose |

## Architecture

```text
                  Client
                    |
                    v
              FastAPI API
                    |
          +---------+---------+
          |                   |
          v                   v
   Document Ingestion    Conversational Chat
          |                   |
          v                   v
    Text Extraction      Intent Detection
          |                   |
          v              +----+----+
      Chunking           |         |
          |              v         v
          v             RAG     Interview
      Embeddings         |       Booking
          |              |         |
          v              v         v
        Qdrant         Redis    PostgreSQL
          |
          v
      PostgreSQL
   (Document Metadata)
```

## Project Structure

```text
document-intelligence-api/
│
├── src/
│   └── document_intelligence/
│       ├── api/
│       │   └── v1/
│       │       └── endpoints/
│       │           ├── documents.py
│       │           └── chat.py
│       │
│       ├── core/
│       │   ├── config.py
│       │   └── logging.py
│       │
│       ├── db/
│       │   ├── base.py
│       │   ├── qdrant.py
│       │   ├── redis.py
│       │   └── session.py
│       │
│       ├── dependencies/
│       │   └── services.py
│       │
│       ├── models/
│       │   ├── booking.py
│       │   └── document.py
│       │
│       ├── repositories/
│       │   ├── booking_repository.py
│       │   └── document_repository.py
│       │
│       ├── schemas/
│       │   ├── booking.py
│       │   ├── chat.py
│       │   └── document.py
│       │
│       ├── services/
│       │   ├── booking_service.py
│       │   ├── chunking_service.py
│       │   ├── embedding_service.py
│       │   ├── extraction_service.py
│       │   ├── ingestion_service.py
│       │   ├── memory_service.py
│       │   ├── rag_service.py
│       │   ├── vector_service.py
│       │   ├── llm_service.py
│       │   └── conversation_service.py
│       │
│       └── main.py
│
├── migrations/
├── tests/
├── .env.example
├── alembic.ini
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## Prerequisites

Make sure the following are installed:

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- Groq API key

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd document-intelligence-api
```

### 2. Install dependencies

Using uv:

```bash
uv sync
```

Alternatively, using pip:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
APP_NAME=Document Intelligence API
APP_ENV=development
DEBUG=true

DATABASE_URL=postgresql+psycopg://postgres:password@127.0.0.1:55432/document_db

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=

REDIS_URL=redis://localhost:6379/0

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Replace the database credentials and Groq API key with your local configuration.

**Important:** Never commit your `.env` file or expose API keys publicly.

### 4. Start the infrastructure services

Start PostgreSQL, Qdrant, and Redis using Docker Compose:

```bash
docker compose up -d
```

Verify that the containers are running:

```bash
docker compose ps
```

### 5. Run database migrations

```bash
uv run alembic upgrade head
```

### 6. Start the application

```bash
uv run uvicorn document_intelligence.main:app --reload
```

The API will be available at:

- API base URL: `http://127.0.0.1:8000`
- Swagger documentation: `http://127.0.0.1:8000/docs`
- ReDoc documentation: `http://127.0.0.1:8000/redoc`
- Health check: `http://127.0.0.1:8000/health`

## API Endpoints

All application endpoints use the `/api/v1` prefix.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/documents/upload` | Upload and ingest PDF or TXT documents |
| POST | `/api/v1/chat/retrieve` | Retrieve relevant document chunks |
| POST | `/api/v1/chat/` | Conversational RAG and interview booking |
| GET | `/health` | Check infrastructure service connectivity |

### 1. Document Ingestion

**Endpoint:** `POST /api/v1/documents/upload`

Upload a PDF or TXT document using multipart form data.

Parameters:

| Parameter | Type | Description |
|---|---|---|
| file | File | PDF or TXT document |
| chunking_strategy | String | `fixed_size` or `recursive` |

Example response:

```json
{
  "id": "document-uuid",
  "original_filename": "research.pdf",
  "file_type": "pdf",
  "file_size_bytes": 10240,
  "chunking_strategy": "recursive",
  "chunk_count": 15,
  "qdrant_collection": "documents",
  "status": "processed",
  "created_at": "2026-12-04T10:00:00Z",
  "message": "Document uploaded and processed successfully."
}
```

### 2. Document Retrieval

**Endpoint:** `POST /api/v1/chat/retrieve`

Example request:

```json
{
  "question": "What is Retrieval-Augmented Generation?",
  "top_k": 5
}
```

Returns the most relevant document chunks based on semantic similarity.

### 3. Conversational RAG

**Endpoint:** `POST /api/v1/chat/`

Example request:

```json
{
  "question": "What is Retrieval-Augmented Generation?",
  "conversation_id": null,
  "top_k": 5
}
```

The API generates a conversation ID when one is not provided. Use the returned ID in subsequent requests to continue the same conversation.

Example response:

```json
{
  "conversation_id": "conversation-uuid",
  "question": "What is Retrieval-Augmented Generation?",
  "answer": "Retrieval-Augmented Generation combines information retrieval with language generation...",
  "response_type": "rag",
  "booking_id": null,
  "sources": []
}
```

### 4. Interview Booking

Interview scheduling is handled through the conversational chat endpoint.

Example conversation:

```text
User: I would like to schedule an interview.

Assistant: Sure! May I have your name?

User: Alex Morgan.

Assistant: What is your email address?

User: alex@example.com.

Assistant: What date would you prefer?

User: December 10, 2026.

Assistant: What time would you prefer?

User: 2:30 PM.

Assistant: Here are your booking details...
           Please confirm to proceed.

User: confirm.

Assistant: Your interview has been successfully booked.
```

The booking is saved in PostgreSQL after confirmation.

## Testing

Run the automated test suite:

```bash
uv run pytest tests/ -v
```

Run code quality checks:

```bash
uv run ruff check .
```

Format the code:

```bash
uv run ruff format .
```

The project includes tests covering:

- Document ingestion and error handling.
- Chunking strategies and input validation.
- Conversational RAG and retrieval endpoints.
- Interview booking and confirmation workflows.
- Booking cancellation and validation.

## Design Considerations

- **Modular architecture:** Separates API endpoints, services, repositories, schemas, and database infrastructure.
- **Custom RAG implementation:** Retrieval, context construction, and LLM generation are explicitly orchestrated rather than delegated to a prebuilt RetrievalQAChain.
- **Vector storage:** Qdrant stores semantic embeddings and associated document chunk metadata.
- **Conversation persistence:** Redis maintains conversation history and temporary booking state.
- **Relational persistence:** PostgreSQL stores document metadata and confirmed interview bookings.
- **Validation:** Pydantic schemas and service-level checks validate incoming data.
- **Configuration:** Environment variables are managed using Pydantic Settings.
