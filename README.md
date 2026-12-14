# Polars Documentation RAG Copilot

In this project, I developed a Retrieval-Augmented Generation (RAG) model to answer questions about Python Polars library strictly using some of its official documentation.

## KEY FEATURES

- **Zero Legacy Wrappers & No Pickle:** Built directly on `faiss-cpu`, `numpy` and plain `documents.json` metadata storage, avoiding `langchain_community` deprecations and unsafe pickle deserialization.

- **Structure-Aware Chunking:** Splits Markdown files hierarchically by headers (`#`, `##`, `###`) before applying recursive character chunking to preserve section context.

- **Semantic Filtering:** Filters out off-topic or low-similarity queries using a distance threshold before calling the LLM, preventing hallucinations or unnecessary API calls. 

- **Grounded Generation:** Uses `BAAI/bge-small-en-v1.5` for local CPU embeddings and `gemini-3.5-flash-lite` with low temperature to generate concise, source-cited answers. 

## QUICKSTART

1. **Set Up The Virtual Environment:** From the project root, create and activate a virtual environment, then install the required dependencies:
    
    Create the virtual environment: `python -m venv .venv`

    Activate it: `.venv\Scripts\Activate.ps1`

    Install packages: `pip install -r requirements.txt`

2. **Introduce Your API Key:** Create a `.env` file in the project and add your Gemini API key:

    `GEMINI_API_KEY=your_gemini_api_key_here`

3. **Build The Vector Index:** Place your Polars `.md` documentation files inside `data/raw_docs/` and run:

    `python -m src.ingest`

4. **Start The Interactive Copilot:** Run:

    `python -m src.rag_engine`