import unittest
from unittest.mock import patch

from frontend.app import (
    build_guided_learning_goal,
    ensure_course_index_ready,
    is_missing_course_material_error,
)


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

    @patch("frontend.app.post_json")
    @patch("frontend.app.get_json")
    def test_personal_library_can_be_used_without_shared_course_index(self, get_json, post_json):
        get_json.side_effect = [
            {"built": False, "chunk_count": 0},
            {"personal": {"chunk_count": 4}},
        ]

        result = ensure_course_index_ready()

        self.assertEqual("personal", result["source"])
        post_json.assert_not_called()

    def test_in_process_http_error_is_recognized_without_requests_type(self):
        class Response:
            text = '{"detail":"请先解析课件，再构建索引"}'

        error = RuntimeError("400 Bad Request")
        error.response = Response()

        self.assertTrue(is_missing_course_material_error(error))


class GuidedLearningGoalTest(unittest.TestCase):
    def test_beginner_without_topic_uses_history_or_course_entry_point(self):
        goal, max_steps = build_guided_learning_goal(
            learning_state="刚开始接触这门课",
            available_time="20分钟标准学习",
            selected_concept="",
        )

        self.assertIn("学习记录", goal)
        self.assertIn("课程起点", goal)
        self.assertIn("先修", goal)
        self.assertEqual(4, max_steps)

    def test_practice_plan_uses_selected_concept_and_time_budget(self):
        goal, max_steps = build_guided_learning_goal(
            learning_state="大致理解，想通过练习检查",
            available_time="10分钟快速开始",
            selected_concept="CBOW",
        )

        self.assertIn("CBOW", goal)
        self.assertIn("1道", goal)
        self.assertEqual(3, max_steps)


if __name__ == "__main__":
    unittest.main()
