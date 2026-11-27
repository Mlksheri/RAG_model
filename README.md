# Naive RAG Pipeline

A simple baseline RAG implementation using **fixed-size chunking + FAISS vector search**.

## Pipeline

1. **Process** → Split documents into overlapping word-based chunks
2. **Index** → Embed chunks with `all-MiniLM-L6-v2`, store in FAISS (inner product)
3. **Retrieve** → Top-k cosine similarity match against the query embedding
4. **Generate** → LLM answers using only retrieved context

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # optional — pipeline runs without it
python basic_rag.py