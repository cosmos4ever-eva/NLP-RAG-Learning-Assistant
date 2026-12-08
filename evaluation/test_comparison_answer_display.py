import unittest
from streamlit.testing.v1 import AppTest

class ComparisonAnswerTest(unittest.TestCase):
    def test_solution_is_inside_default_closed_expander(self):
        for label in ('**参考答案：**', '**参考答案**：', '#### 参考答案', '参考答案：'):
            with self.subTest(label=label):
                answer = '### 判断规则\n对比规则\n### 辨析小题\n**题目：** 请选择方法\n\n' + label + ' TF-IDF\n\n**解析：** 词频权重'
                page = AppTest.from_string('from frontend.app import render_concept_comparison\nrender_concept_comparison(' + repr(answer) + ')').run()
                self.assertFalse(page.exception)
                self.assertEqual(1, len(page.expander))
                self.assertFalse(page.expander[0].proto.expanded)
                self.assertNotIn('TF-IDF', page.markdown[0].value)
                self.assertIn('请选择方法', page.markdown[0].value)
                self.assertIn('TF-IDF', page.expander[0].markdown[0].value)
                self.assertIn('词频权重', page.expander[0].markdown[0].value)

    def test_comparison_without_exercise_is_preserved(self):
        page = AppTest.from_string("from frontend.app import render_concept_comparison\nrender_concept_comparison('### 对比表格\\n资料不足')").run()
        self.assertFalse(page.exception)
        self.assertEqual(0, len(page.expander))
        self.assertIn('资料不足', page.markdown[0].value)

    def test_bold_exercise_heading_also_hides_solution(self):
        answer = '**辨析小题**\n\n**题目：** 区分两种方法\n\n**参考答案：** One-hot\n\n**解析：** 身份表示'
        page = AppTest.from_string('from frontend.app import render_concept_comparison\nrender_concept_comparison(' + repr(answer) + ')').run()
        self.assertEqual(1, len(page.expander))
        self.assertFalse(page.expander[0].proto.expanded)
        self.assertNotIn('One-hot', page.markdown[0].value)
