# Implementation Plan: Knowledge Graph + RAG QA System

## Goal Description
Build a "Hybrid RAG" system that combines traditional Vector Search with Knowledge Graph extraction. This allows the system to not only find relevant chunks (Vector) but also understand relationships between entities (Graph) to provide more structured and context-aware answers.

## Proposed Changes

### Core System
- **[NEW] config.py**: Centralized configuration and API key validation.
- **[NEW] .env.example**: Template for environment variables.
- **[NEW] requirements.txt**: Project dependencies.

### Utilities (`utils/`)
- **[NEW] document_loader.py**: Handles PDF and Text file ingestion.
- **[NEW] chunker.py**: Splits text into manageable units for indexing.
- **[NEW] embedder.py**: Manages vector embeddings (FAISS) and LLM initialization.
- **[NEW] retriever.py**: **The Core Logic.** Extracts triples (S-V-O) using an LLM, builds a NetworkX graph, and performs hybrid search.
- **[NEW] validator.py**: Ensures data integrity and safety.

### Frontend
- **[NEW] app.py**: Streamlit interface with sidebar for file upload, chat window, and graph visualization (via `streamlit-agraph` or `plotly`).

### Testing
- **[NEW] test_validation.py**: Automated tests to ensure the system is ready for presentation.

## Verification Plan

### Automated Tests
- Run `pytest test_validation.py` (or equivalent python script) to verify:
  1. Dependencies and imports.
  2. API key loading.
  3. Text chunking logic.
  4. Vector embedding generation.
  5. End-to-end small-scale query.

### Manual Verification
1. `streamlit run app.py`
2. Upload a sample business report or scientific paper.
3. Ask "What are the key entities and how do they relate?"
4. Verify the response includes citations and relationship context.
