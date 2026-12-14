import argparse
import json
import logging
from pathlib import Path
import shutil

import faiss
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "raw_docs"
INDEX_DIR = PROJECT_ROOT / "vectorstore" / "faiss_index"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def configure_logging(verbose: bool = False) -> None:
    """Configure root logging for the ingestion pipeline."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def load_markdown_documents(docs_dir: Path) -> list[Document]:
    """Load all Markdown files recursively from the documentation directory."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documentation directory not found: '{docs_dir}'.")

    md_files = sorted(docs_dir.rglob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown (*.md) files found in '{docs_dir}'.")

    documents: list[Document] = []
    for path in md_files:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            logger.warning("Skipping empty Markdown file: %s", path.name)
            continue
        rel_source = path.relative_to(docs_dir).as_posix()
        documents.append(Document(page_content=content, metadata={"source": rel_source}))

    logger.info("Loaded %d Markdown files from %s", len(documents), docs_dir)
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents by Markdown headers first, then recursively by size."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: list[Document] = []
    for doc in documents:
        base_metadata = dict(doc.metadata)
        header_sections = header_splitter.split_text(doc.page_content)

        for section in header_sections:
            merged_metadata = {**base_metadata, **section.metadata}
            sub_chunks = text_splitter.create_documents(
                [section.page_content],
                metadatas=[merged_metadata],
            )
            chunks.extend(sub_chunks)

    logger.info(
        "Created %d chunks (chunk_size=%d, chunk_overlap=%d)",
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def build_embeddings_model(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Initialize the local HuggingFace embedding model."""
    logger.info("Loading embedding model '%s' on CPU...", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def save_faiss_index(
    chunks: list[Document],
    embeddings_model: HuggingFaceEmbeddings,
    output_dir: Path,
    clean_existing: bool = True,
) -> None:
    """Compute embeddings, build a flat L2 FAISS index, and persist index + metadata."""
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty chunk list.")

    if clean_existing and output_dir.exists():
        logger.info("Removing existing index directory at %s", output_dir)
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    texts = [chunk.page_content for chunk in chunks]
    logger.info("Generating embeddings for %d chunks...", len(texts))
    vectors = embeddings_model.embed_documents(texts)
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)

    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError(
            f"Unexpected embedding matrix shape {matrix.shape} for {len(texts)} chunks."
        )

    dimension = matrix.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(matrix)

    index_path = output_dir / "index.faiss"
    docs_path = output_dir / "documents.json"
    manifest_path = output_dir / "manifest.json"

    faiss.write_index(index, str(index_path))

    records = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]
    docs_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "embedding_model": EMBEDDING_MODEL,
        "dimension": dimension,
        "num_vectors": int(index.ntotal),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Persisted FAISS index (%d vectors, dim=%d) and %d records to %s",
        index.ntotal,
        dimension,
        len(records),
        output_dir,
    )


def run_ingestion(
    docs_dir: Path = DOCS_DIR,
    output_dir: Path = INDEX_DIR,
    clean_existing: bool = True,
) -> None:
    """Run the full documentation ingestion pipeline."""
    documents = load_markdown_documents(docs_dir)
    chunks = split_documents(documents)
    embeddings_model = build_embeddings_model(EMBEDDING_MODEL)
    save_faiss_index(
        chunks=chunks,
        embeddings_model=embeddings_model,
        output_dir=output_dir,
        clean_existing=clean_existing,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Polars docs into a FAISS index.")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help="Path to directory containing Polars Markdown documentation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=INDEX_DIR,
        help="Output directory for the FAISS index and metadata files.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not wipe the output directory before writing index files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    logger.info("Starting Polars documentation ingestion...")
    run_ingestion(
        docs_dir=args.docs_dir,
        output_dir=args.output_dir,
        clean_existing=not args.no_clean,
    )
    logger.info("Ingestion completed successfully.")


if __name__ == "__main__":
    main()