import uuid
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from run_eval import pack_to_budget

_EMBEDDER = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")


def embed_text(text: str) -> list[float]:
    return next(_EMBEDDER.embed([text])).tolist()


class NaiveRAG:
    """Rung 1: Raw dialogue turns + dense vector retrieval."""
    name = "1_naive_rag"

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.qc = QdrantClient(":memory:")
        self.qc.create_collection(
            collection_name="mem",
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    def ingest(self, turn: dict) -> None:
        content = f"{turn['speaker']}: {turn['text']}"
        self.qc.upsert(
            collection_name="mem",
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embed_text(content),
                    payload={
                        "content": content,
                        "timestamp": turn["session_time"],
                        "source_turn_ids": [turn["dia_id"]],
                    },
                )
            ],
        )

    def retrieve(self, query: str, max_tokens: int, gold_evidence: list[str]) -> tuple[str, list[str]]:
        res = self.qc.query_points(collection_name="mem", query=embed_text(query), limit=20)
        lines, turn_ids = [], []
        for p in res.points:
            line = f"[{p.payload['timestamp']}] {p.payload['content']}"
            # Stop once the next line would exceed the 1,000-token cap
            if len(pack_to_budget(lines + [line], max_tokens).splitlines()) == len(lines):
                break
            lines.append(line)
            turn_ids.extend(p.payload["source_turn_ids"])
        return "\n".join(lines), list(dict.fromkeys(turn_ids))
