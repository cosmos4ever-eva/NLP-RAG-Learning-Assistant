"""Visitor-isolated personal document indexes for the public demo.

This is intentionally an in-memory session overlay. It never writes user
documents into the shared course index. Durable multi-device storage requires
an authenticated user ID and an external database/object store.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from uuid import uuid4

from demo_guard import get_current_visitor_key
from shared.schemas import ChunkItem, SearchResult
from vector_search.retriever import VectorRetriever


@dataclass
class VisitorLibraryState:
    documents: dict[str, dict] = field(default_factory=dict)
    retriever: VectorRetriever = field(
        default_factory=lambda: VectorRetriever(persist_index=False)
    )


class PersonalLibraryStore:
    def __init__(self):
        self._visitors: dict[str, VisitorLibraryState] = {}
        self._lock = RLock()

    def _state_for_current_visitor(self) -> VisitorLibraryState:
        key = get_current_visitor_key()
        with self._lock:
            return self._visitors.setdefault(key, VisitorLibraryState())

    @staticmethod
    def _rebuild(state: VisitorLibraryState) -> None:
        chunks = [
            chunk
            for document in state.documents.values()
            for chunk in document["chunks"]
        ]
        state.retriever = VectorRetriever(persist_index=False)
        if chunks:
            state.retriever.build_index(chunks)

    def add_document(self, filename: str, chunks: list[ChunkItem]) -> dict:
        state = self._state_for_current_visitor()
        document_id = uuid4().hex
        private_chunks = []
        for index, chunk in enumerate(chunks):
            private_chunks.append(
                chunk.model_copy(
                    update={
                        "chunk_id": f"personal_{document_id}_c{index}",
                        "source": filename,
                        "chunk_index": index,
                        "library_scope": "personal",
                    }
                )
            )
        with self._lock:
            state.documents[document_id] = {
                "document_id": document_id,
                "filename": filename,
                "chunk_count": len(private_chunks),
                "chunks": private_chunks,
            }
            self._rebuild(state)
        return self._public_document(state.documents[document_id])

    @staticmethod
    def _public_document(document: dict) -> dict:
        return {
            "document_id": document["document_id"],
            "filename": document["filename"],
            "chunk_count": document["chunk_count"],
        }

    def list_documents(self) -> list[dict]:
        state = self._state_for_current_visitor()
        with self._lock:
            return [self._public_document(item) for item in state.documents.values()]

    def delete_document(self, document_id: str) -> bool:
        state = self._state_for_current_visitor()
        with self._lock:
            if document_id not in state.documents:
                return False
            del state.documents[document_id]
            self._rebuild(state)
            return True

    def search_context(self, query: str, top_k: int = 3) -> list[SearchResult]:
        state = self._state_for_current_visitor()
        if not state.documents:
            return []
        return state.retriever.search_context(
            query,
            top_k=top_k,
            neighbor_window=2,
        )

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        state = self._state_for_current_visitor()
        if not state.documents:
            return []
        return state.retriever.search(query, top_k=top_k)

    def status(self) -> dict:
        state = self._state_for_current_visitor()
        documents = self.list_documents()
        return {
            "document_count": len(documents),
            "chunk_count": sum(item["chunk_count"] for item in documents),
            "documents": documents,
            "persistence": "session",
        }


_personal_library = PersonalLibraryStore()


def get_personal_library() -> PersonalLibraryStore:
    return _personal_library
