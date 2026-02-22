import os
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional
from pathlib import Path

# ChromaDB directory name pattern (persistent DB folders)
CHROMA_DIR_PATTERN = "chroma_db*"

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    # Directories that are real directories and match chroma_db* pattern
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and d.name.startswith("chroma_db")]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            collections = client.list_collections()

            for coll in collections:
                key = f"{chroma_dir.name}_{coll.name}"
                try:
                    count = coll.count()
                except Exception:
                    count = 0
                backends[key] = {
                    "directory": str(chroma_dir),
                    "collection_name": coll.name,
                    "display_name": f"{chroma_dir.name} / {coll.name} ({count} docs)",
                    "document_count": str(count),
                }
        except Exception as e:
            err_msg = str(e)
            if len(err_msg) > 80:
                err_msg = err_msg[:77] + "..."
            key = f"{chroma_dir.name}_error"
            backends[key] = {
                "directory": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (error: {err_msg})",
                "document_count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    api_key = os.environ.get("CHROMA_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    emb_fn = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
        api_base="https://openai.vocareum.com/v1",
    ) if api_key else None
    if emb_fn:
        collection = client.get_collection(name=collection_name, embedding_function=emb_fn)
    else:
        collection = client.get_collection(name=collection_name)
    return collection


def retrieve_documents(collection, query: str, n_results: int = 3,
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    where_filter = None
    if mission_filter and mission_filter.lower() not in ("all", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )
    return results


def format_context(
    documents: List[str],
    metadatas: List[Dict],
    ids: Optional[List[str]] = None,
    distances: Optional[List[float]] = None,
) -> str:
    """Format retrieved chunks into a single context string with clear separators and source attributions.
    Deduplicates by id (or content) to avoid repeated snippets; sorts by distance (best first) when available.
    """
    if not documents:
        return ""

    # Build list of (doc, meta, id, distance) and sort by score (ascending distance = best first)
    n = len(documents)
    meta_list = metadatas if len(metadatas) >= n else (metadatas + [{}] * (n - len(metadatas)))
    id_list = (ids or [])[:n] if ids else [None] * n
    dist_list = (distances or [])[:n] if distances else [None] * n
    triples = list(zip(documents, meta_list, id_list, dist_list))
    if distances and len(distances) >= n:
        triples.sort(key=lambda x: (x[3] if x[3] is not None else float("inf")))

    # Deduplicate by id or by content hash to avoid repeated snippets
    seen = set()
    unique = []
    for doc, meta, doc_id, _ in triples:
        key = doc_id if doc_id is not None else (doc.strip()[:200] if doc else "")
        if key in seen:
            continue
        seen.add(key)
        unique.append((doc, meta))

    parts = ["=== Retrieved context (use only this to answer; cite sources when possible) ===\n"]
    for i, (doc, meta) in enumerate(unique, 1):
        mission = (meta or {}).get("mission", "unknown")
        mission_clean = mission.replace("_", " ").title()
        source = (meta or {}).get("source", "unknown")
        category = (meta or {}).get("document_category", "unknown")
        category_clean = category.replace("_", " ").title()

        header = f"[Source {i}] Mission: {mission_clean} | Document: {source} | Category: {category_clean}"
        parts.append(header)
        max_len = 2000
        text = doc if len(doc) <= max_len else doc[:max_len] + "..."
        parts.append(text)
        parts.append("")

    return "\n".join(parts).strip()
