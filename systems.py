"""The three memory systems under comparison.

NaiveRAG      - flat chunk store, top-k dense retrieval.
AtomicMAG     - atomic MemoryNodes in Qdrant, flat retrieval.
EvolvingMAG   - atomic MemoryNodes plus a NetworkX graph that is grown as
                conversations are ingested and traversed at query time.

All systems expose the same interface:
    ingest(sessions) -> None
    retrieve(question, k) -> list[MemoryNode]
    answer(question, k) -> str
"""

from trace_db import MemoryNode


class BaseSystem:
    name = "base"

    def ingest(self, sessions: list[list[dict]]) -> None:
        raise NotImplementedError

    def retrieve(self, question: str, k: int) -> list[MemoryNode]:
        raise NotImplementedError

    def answer(self, question: str, k: int = 10) -> str:
        raise NotImplementedError


class NaiveRAG(BaseSystem):
    name = "naive_rag"


class AtomicMAG(BaseSystem):
    name = "atomic_mag"


class EvolvingMAG(BaseSystem):
    name = "evolving_mag"
