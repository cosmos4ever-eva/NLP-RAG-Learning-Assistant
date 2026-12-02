import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from demo_guard import reset_current_visitor, set_current_visitor
from personal_library.store import PersonalLibraryStore
from shared.schemas import ChunkItem
from fastapi.testclient import TestClient
from main import app


def _chunk(chunk_id: str, text: str, source: str = "notes.pdf") -> ChunkItem:
    return ChunkItem(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page=1,
        chunk_index=0,
        library_scope="personal",
    )


class PersonalLibraryIsolationTest(unittest.TestCase):
    def setUp(self):
        self.store = PersonalLibraryStore()

    def test_documents_and_search_are_isolated_by_current_visitor(self):
        alice = set_current_visitor("alice")
        try:
            self.store.add_document("alice-notes.pdf", [_chunk("a1", "CBOW 使用上下文预测中心词")])
            self.assertEqual(1, len(self.store.list_documents()))
            self.assertTrue(self.store.search_context("CBOW", top_k=2))
        finally:
            reset_current_visitor(alice)

        bob = set_current_visitor("bob")
        try:
            self.assertEqual([], self.store.list_documents())
            self.assertEqual([], self.store.search_context("CBOW", top_k=2))
        finally:
            reset_current_visitor(bob)

    def test_deleting_document_rebuilds_only_that_visitors_index(self):
        alice = set_current_visitor("alice")
        try:
            first = self.store.add_document("first.pdf", [_chunk("a1", "词向量表示语义")])
            self.store.add_document("second.pdf", [_chunk("a2", "LSTM 包含门控结构", "second.pdf")])
            self.assertTrue(self.store.delete_document(first["document_id"]))
            self.assertEqual(["second.pdf"], [item["filename"] for item in self.store.list_documents()])
            self.assertEqual([], self.store.search_context("词向量", top_k=2))
            self.assertTrue(self.store.search_context("LSTM", top_k=2))
        finally:
            reset_current_visitor(alice)

    def test_personal_chunks_never_persist_to_shared_index(self):
        visitor = set_current_visitor("alice")
        try:
            self.store.add_document("notes.pdf", [_chunk("a1", "Skip-gram 预测上下文")])
            state = self.store._state_for_current_visitor()
            self.assertFalse(state.retriever.persist_index)
            self.assertEqual("personal", state.retriever.chunks[0].library_scope)
        finally:
            reset_current_visitor(visitor)


class PersonalLibraryApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_public_deployment_starts_with_seven_fixed_course_documents(self):
        status = self.client.get(
            "/api/library/status",
            headers={"X-Demo-Visitor-ID": "fixed-library-check"},
        )

        self.assertEqual(200, status.status_code)
        payload = status.json()["course"]
        self.assertEqual(7, payload["document_count"])
        self.assertTrue(payload["index"]["built"])
        self.assertGreater(payload["index"]["chunk_count"], 0)

    @patch("personal_library.parse_single_file")
    def test_upload_list_and_delete_stay_in_request_visitor_namespace(self, parse_file):
        parse_file.return_value = {
            "filename": "temporary.pdf",
            "full_text": "Word2Vec",
            "chunks": [_chunk("temporary", "Word2Vec 学习词向量")],
            "chunk_count": 1,
        }
        alice_headers = {"X-Demo-Visitor-ID": "api-alice"}
        bob_headers = {"X-Demo-Visitor-ID": "api-bob"}

        uploaded = self.client.post(
            "/api/library/personal/upload",
            headers=alice_headers,
            files={"file": ("my-notes.pdf", b"fake-pdf", "application/pdf")},
        )
        self.assertEqual(200, uploaded.status_code)
        document_id = uploaded.json()["document_id"]

        self.assertEqual(
            1,
            self.client.get("/api/library/status", headers=alice_headers)
            .json()["personal"]["document_count"],
        )
        self.assertEqual(
            0,
            self.client.get("/api/library/status", headers=bob_headers)
            .json()["personal"]["document_count"],
        )
        self.assertEqual(
            404,
            self.client.delete(
                f"/api/library/personal/{document_id}", headers=bob_headers
            ).status_code,
        )
        self.assertEqual(
            200,
            self.client.delete(
                f"/api/library/personal/{document_id}", headers=alice_headers
            ).status_code,
        )


if __name__ == "__main__":
    unittest.main()
