# 🧠 Knowledge Graph + RAG QA System (Gemini Edition)

A high-performance Retrieval-Augmented Generation (RAG) system that synergizes **Vector-based Semantic Search** with **Structured Knowledge Graph Extraction** to provide deep, context-aware, and highly accurate answers.

---

## 🌟 Key Features

*   **Hybrid Retrieval Architecture**: Combines the semantic breadth of FAISS vector search with the structural precision of NetworkX Knowledge Graphs.
*   **Powered by Google Gemini**: 
    - **LLM**: `models/gemini-flash-latest` (Fast, efficient, and cost-effective).
    - **Embeddings**: `models/gemini-embedding-001` (Premium vector representation).
*   **Dynamic Graph Construction**: Automated extraction of (Subject | Relation | Object) triples from raw text and PDFs.
*   **Intuitive Streamlit UI**: A professional, easy-to-use interface for document processing and conversational QA.
*   **Resilient Rate Limiting**: Built-in protection for Google AI free-tier accounts.

---

## 🚀 Quick Start Guide

### 1. Clone & Environment
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd internshipproject1
```

### 2. Configure API Keys
1. Create a `.env` file from the provided `.env.example`.
2. Add your **GOOGLE_API_KEY**. Get yours at [Google AI Studio](https://aistudio.google.com/).

### 3. Installation
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

### 4. Launch the App
```bash
streamlit run app.py
```

---

## 🛠 Project Architecture

*   **Ingestion**: Recursive character splitting with metadata preservation.
*   **Vector DB**: FAISS index for high-speed similarity search.
*   **Logic**: LangChain-powered hybrid context merging.
*   **Test Suite**: Included `test_validation.py` for environment and component checks.

---

## 📁 Repository Structure

```text
├── app.py              # Streamlit Frontend
├── config.py           # Central Configuration & Validation
├── utils/              # Core Logic (Embedder, Retriever, Chunker)
├── data/               # Persistent Storage for Samples
├── .env.example        # Environment Template
└── test_validation.py  # Health-check Suite
```

---

## 🧪 Validation
Run the built-in test suite to ensure your environment is configured correctly:
```bash
python test_validation.py
```

## 🌐 Deployment
This project is deployment-ready for **Streamlit Community Cloud** and **Hugging Face Spaces**.
1. **GitHub**: Push this repository to a public GitHub account.
2. **Platform**: Connect the repo to Streamlit or Hugging Face.
3. **Secrets**: Add your `GOOGLE_API_KEY` to the platform's secret manager.

---
*Developed for College Internship Project | 2026*
