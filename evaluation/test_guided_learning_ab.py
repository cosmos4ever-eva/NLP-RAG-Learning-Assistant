import unittest

from run_guided_learning_ab import score, TOPICS, exam_prompt


class GuidedScoringTest(unittest.TestCase):
    def test_unknown_and_wrong_receive_no_credit(self):
        self.assertEqual(1, score([True, False, None], [True, True, False]))

    def test_strings_are_not_silently_cast_to_booleans(self):
        with self.assertRaises(ValueError):
            score(["false"], [False])

    def test_exam_does_not_include_practice_feedback_or_keys(self):
        topic = TOPICS["word2vec"]
        prompt = exam_prompt("中等基础", topic["post"], "记得词向量")
        self.assertNotIn(topic["feedback"], prompt)
        self.assertNotIn(str(topic["key"]), prompt)
        self.assertIn("记得词向量", prompt)

    def test_all_parallel_forms_have_nine_items(self):
        for topic in TOPICS.values():
            self.assertEqual(9, len(topic["pre"]))
            self.assertEqual(9, len(topic["post"]))
            self.assertEqual(9, score(topic["key"], topic["key"]))
