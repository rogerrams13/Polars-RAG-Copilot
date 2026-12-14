import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import faiss
from google import genai
from google.genai import types
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "vectorstore" / "faiss_index"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GEMINI_MODEL = "gemini-3.5-flash-lite"

TOP_K = 4
MAX_DISTANCE = 1.35

SYSTEM_INSTRUCTION = (
    "You are a technical assistant specialized in the Python Polars library. "
    "Answer strictly based on the provided documentation context. "
    "If the answer cannot be found in the context, state clearly that you do not have "
    "enough information in the provided documentation without guessing or inventing facts. "
    "Always cite the source file and section when available, and include concise, "
    "accurate Polars code examples when helpful."
)


def configure_logging(verbose: bool = False, debug: bool = False) -> None:
    """Keep default CLI output clean; show INFO with --verbose and DEBUG with --debug."""
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy_logger in ("httpx", "httpx2", "urllib3", "google_genai", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def build_embeddings_model(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Load the local HuggingFace embedding model used during ingestion."""
    logger.info("Loading embedding model '%s' on CPU...", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_index_and_docs(index_dir: Path = INDEX_DIR) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Load the FAISS index and corresponding JSON metadata records."""
    index_path = index_dir / "index.faiss"
    docs_path = index_dir / "documents.json"
    manifest_path = index_dir / "manifest.json"

    if not index_path.exists() or not docs_path.exists():
        raise FileNotFoundError(
            f"FAISS index files not found in '{index_dir}'. "
            "Run 'python -m src.ingest' before starting the RAG engine."
        )

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indexed_model = manifest.get("embedding_model")
        if indexed_model and indexed_model != EMBEDDING_MODEL:
            logger.warning(
                "Index was built with '%s', but engine is configured with '%s'.",
                indexed_model,
                EMBEDDING_MODEL,
            )

    logger.info("Loading FAISS index from %s", index_path)
    index = faiss.read_index(str(index_path))

    logger.info("Loading document records from %s", docs_path)
    records: list[dict[str, Any]] = json.loads(docs_path.read_text(encoding="utf-8"))

    if index.ntotal != len(records):
        raise ValueError(
            f"Index/metadata mismatch: FAISS index contains {index.ntotal} vectors, "
            f"but documents.json contains {len(records)} records."
        )

    logger.info("Vectorstore ready: %d indexed chunks.", index.ntotal)
    return index, records


def search_similar_chunks(
    query: str,
    index: faiss.Index,
    records: list[dict[str, Any]],
    embeddings_model: HuggingFaceEmbeddings,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
) -> list[dict[str, Any]]:
    """Embed the query, search FAISS, and filter results by max L2 distance."""
    if index.ntotal == 0:
        logger.warning("FAISS index is empty; returning no results.")
        return []

    query_vector = embeddings_model.embed_query(query)
    query_matrix = np.ascontiguousarray([query_vector], dtype=np.float32)

    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_matrix, k)

    matches: list[dict[str, Any]] = []
    for dist, idx in zip(distances[0], indices[0]):
        distance = float(dist)
        if idx < 0 or idx >= len(records):
            logger.debug("Skipping invalid FAISS index idx=%d (distance=%.4f)", idx, distance)
            continue

        logger.debug("Candidate idx=%d | distance=%.4f | source=%s",
                     idx, distance, records[idx].get("metadata", {}).get("source"))

        if distance > max_distance:
            logger.debug(
                "Filtered out chunk idx=%d because distance %.4f > max_distance %.4f",
                idx,
                distance,
                max_distance,
            )
            continue

        item = {
            "page_content": records[idx]["page_content"],
            "metadata": dict(records[idx].get("metadata", {})),
            "distance": distance,
        }
        matches.append(item)

    logger.info(
        "Retrieved %d/%d chunks within max_distance=%.2f",
        len(matches),
        k,
        max_distance,
    )
    return matches


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with source and heading metadata for the LLM prompt."""
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", "unknown")
        headings = [metadata.get(h) for h in ("h1", "h2", "h3") if metadata.get(h)]
        section = " > ".join(headings) if headings else "General"
        distance = chunk.get("distance")
        score_label = f"{distance:.4f}" if isinstance(distance, (int, float)) else "n/a"

        blocks.append(
            f"[Chunk {i} | Source: {source} | Section: {section} | L2 Distance: {score_label}]\n"
            f"{chunk['page_content']}"
        )

    return "\n\n---\n\n".join(blocks)


def ask_polars_copilot(
    question: str,
    index: faiss.Index,
    records: list[dict[str, Any]],
    embeddings_model: HuggingFaceEmbeddings,
    client: genai.Client,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
) -> dict[str, Any]:
    """Retrieve relevant documentation chunks and generate a grounded answer with Gemini."""
    logger.info("Processing question: %r", question)
    retrieved_chunks = search_similar_chunks(
        query=question,
        index=index,
        records=records,
        embeddings_model=embeddings_model,
        top_k=top_k,
        max_distance=max_distance,
    )

    if not retrieved_chunks:
        logger.info("No chunks met max_distance=%.2f; skipping Gemini API call.", max_distance)
        return {
            "answer": (
                "No sufficiently relevant documentation chunks were found in the indexed "
                "Polars documentation for this question."
            ),
            "sources": [],
            "filtered_out": True,
        }

    context_text = format_context(retrieved_chunks)
    user_prompt = (
        f"POLARS DOCUMENTATION CONTEXT:\n\n"
        f"{context_text}\n\n"
        f"========================================\n"
        f"USER QUESTION:\n{question}"
    )

    logger.info("Calling Gemini model '%s' with %d chunks...", GEMINI_MODEL, len(retrieved_chunks))
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    sources = [
        {
            **chunk.get("metadata", {}),
            "distance": round(chunk["distance"], 4),
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": response.text or "",
        "sources": sources,
        "filtered_out": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive CLI for Polars RAG Copilot.")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEX_DIR,
        help="Path to the FAISS index directory.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Maximum number of candidate chunks to retrieve from FAISS.",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=MAX_DISTANCE,
        help="Maximum allowed L2 distance threshold for keeping retrieved chunks.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging (shows per-chunk distances).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.critical("Missing GEMINI_API_KEY environment variable.")
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your environment or .env file."
        )

    index, records = load_index_and_docs(args.index_dir)
    embeddings_model = build_embeddings_model(EMBEDDING_MODEL)
    client = genai.Client(api_key=api_key)

    print(
        f"\nPolars RAG Copilot ready (top_k={args.top_k}, max_distance={args.max_distance}). "
        "Type 'exit' or 'quit' to leave.\n"
    )

    while True:
        try:
            question = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            print("Exiting. Goodbye!")
            break

        try:
            result = ask_polars_copilot(
                question=question,
                index=index,
                records=records,
                embeddings_model=embeddings_model,
                client=client,
                top_k=args.top_k,
                max_distance=args.max_distance,
            )
            print("\n=== COPILOT ANSWER ===")
            print(result["answer"])
            print("\n=== RETRIEVED SOURCES ===")
            if not result["sources"]:
                print("- None (filtered out by distance threshold)")
            else:
                for source in result["sources"]:
                    print(f"- {source}")
            print()
        except Exception as exc:
            logger.error("Failed while processing query: %s", exc)
            print(f"\nError processing query: {exc}\n")


if __name__ == "__main__":
    main()