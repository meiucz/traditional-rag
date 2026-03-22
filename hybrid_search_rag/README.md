# Hybrid RAG with Pinecone + Gemini

This project implements a full RAG pipeline using **Hybrid Search** (Dense + BM25) for high retrieval accuracy.

## Features
- **Hybrid Search**: Combines semantic meaning (Gemini Dense Vectors) with keyword matching (BM25 Sparse Vectors).
- **Custom BM25**: Includes a robust BM25 implementation that works across Python versions (even 3.13+).
- **Gemini 1.5 Flash**: Uses the latest Gemini model for fast and accurate answer generation.
- **Pinecone Serverless**: Optimized for low-cost, high-performance vector search.

## Prerequisites
- **Python 3.8 - 3.12**: Note that `pinecone-client` currently has a version check that limits it to these versions. 
- **Pinecone API Key**: Get one at [pinecone.io](https://pinecone.io).
- **Google AI API Key**: Get one at [aistudio.google.com](https://aistudio.google.com).

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   Copy `.env.example` to `.env` and add your keys:
   ```bash
   cp .env.example .env
   ```

3. **Run Ingestion**:
   This script chunks your documents (from the `../docs` folder), trains the BM25 encoder, and uploads vectors to Pinecone.
   ```bash
   python ingestion_pipeline.py
   ```

4. **Run Inference**:
   Query your knowledge base and get answers from Gemini.
   ```bash
   python inference_pipeline.py
   ```

## Tuning Alpha (α)
In `inference_pipeline.py`, you can adjust the `alpha` parameter:
- `alpha = 1.0`: Pure semantic search (Dense).
- `alpha = 0.0`: Pure keyword search (BM25).
- `alpha = 0.5`: Balanced hybrid search (Default).
