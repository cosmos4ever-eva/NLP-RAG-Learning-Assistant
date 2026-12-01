import unittest
from unittest.mock import patch

from frontend.app import ensure_course_index_ready, is_missing_course_material_error


class CourseIndexReadinessTest(unittest.TestCase):
    @patch("frontend.app.post_json")
    @patch("frontend.app.get_json")
    def test_existing_index_is_reused(self, get_json, post_json):
        get_json.return_value = {"built": True, "chunk_count": 12}

        result = ensure_course_index_ready()

        self.assertTrue(result["built"])
        post_json.assert_not_called()

    @patch("frontend.app.post_json")
    @patch("frontend.app.get_json")
    def test_missing_index_is_built_from_parsed_chunks(self, get_json, post_json):
        get_json.return_value = {"built": False, "chunk_count": 0}
        post_json.return_value = {"status": "ok", "chunk_count": 12}

        result = ensure_course_index_ready()

        self.assertEqual(12, result["chunk_count"])
        post_json.assert_called_once_with("/api/search/build_index", {})

    def test_in_process_http_error_is_recognized_without_requests_type(self):
        class Response:
            text = '{"detail":"请先解析课件，再构建索引"}'

        error = RuntimeError("400 Bad Request")
        error.response = Response()

        self.assertTrue(is_missing_course_material_error(error))


if __name__ == "__main__":
    unittest.main()
