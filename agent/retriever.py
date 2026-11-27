import json
from pathlib import Path

import chromadb


ROOT = Path(__file__).resolve().parents[1]


class DareRetriever:
    """Retrieve relevant R function records from the DARE ChromaDB index."""

    def __init__(self, root=ROOT, device="cpu"):
        from sentence_transformers import SentenceTransformer

        self.client = chromadb.PersistentClient(path=str(root / "db" / "DARE_db"))
        self.collection = self.client.get_collection("inference")
        self.encoder = SentenceTransformer(
            str(root / "models" / "dare_agent_encoder"), device=device
        )
        self.encoder.eval()

    def retrieve(self, query, top_k=1):
        vectors = self.encoder.encode([query.strip()], show_progress_bar=False)
        result = self.collection.query(
            query_embeddings=vectors.tolist(),
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        ids = result["ids"][0] if result["ids"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        if not ids:
            raise RuntimeError("No candidate functions returned from the index")
        return ids, metadatas

    @staticmethod
    def format_records(metadatas):
        blocks = [
            "=== Information retrieved ===\n"
            + json.dumps(metadata or {}, indent=2, ensure_ascii=False)
            for metadata in metadatas
        ]
        return "\n\n".join(blocks)
