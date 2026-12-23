"""Build the approved project-authored methodology corpus locally."""

from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.document_loader import DocumentLoader
from src.rag.document_registry import DocumentRegistry
from src.rag.embedding_service import EmbeddingService
from src.rag.index_builder import IndexBuilder
from src.rag.text_chunker import TextChunker
from src.rag.vector_store import FaissVectorStore


CONFIG = yaml.safe_load((ROOT / "configs/rag.yaml").read_text(encoding="utf-8"))
paths = [
    ROOT / CONFIG["documents"]["raw_dir"] / filename
    for filename in (
        "insureai_methodology.md",
        "insureai_calibration_and_threshold.md",
        "insureai_explainability_and_visual_evidence.md",
    )
]
if not paths:
    raise SystemExit("No project-authored InsureAI methodology documents found.")
metadata = {
    path.name: {
        "title": path.stem.replace("_", " ").title(),
        "usage_permission": "approved",
        "jurisdiction": "Project methodology only",
    }
    for path in paths
}
embedding = EmbeddingService(
    CONFIG["embedding"]["model_name"],
    cache_directory=ROOT / "artifacts/rag/model_cache",
    local_files_only=True,
    device="cpu",
    dimension=CONFIG["embedding"]["dimension"],
)
store = FaissVectorStore(ROOT / CONFIG["vector_store"]["directory"], dimension=CONFIG["embedding"]["dimension"])
result = IndexBuilder(
    DocumentLoader(max_file_bytes=CONFIG["documents"]["max_file_bytes"]),
    DocumentRegistry(ROOT / CONFIG["documents"]["registry"]),
    TextChunker(**CONFIG["chunking"]),
    embedding,
    store,
).build(paths, source_metadata=metadata)
print(f"Indexed {result['document_count']} project documents into {result['chunk_count']} chunks.")
