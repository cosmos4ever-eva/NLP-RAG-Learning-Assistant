import unittest
from unittest.mock import patch
from frontend import app


class AgentResultPresentationTest(unittest.TestCase):
    def result(self, status='completed'):
        return {
            'status': status,
            'final_answer': '合并后的 Viterbi 解释',
            'tool_calls': [
                {'tool': 'course_qa', 'status': 'success',
                 'arguments': {'question': question},
                 'observation': {'answer': answer}}
                for question, answer in [('先修知识', '旧检索未找到'),
                                         ('怎么工作', '第二次未找到'),
                                         ('HMM解码', '动态规划与回溯矩阵')]
            ],
        }

    @patch('frontend.app.st')
    def test_one_summary_and_collapsed_intermediate_answers(self, st):
        app.render_agent_result(self.result())
        st.markdown.assert_any_call('合并后的 Viterbi 解释')
        st.expander.assert_called_once()
        self.assertFalse(st.expander.call_args.kwargs['expanded'])
        self.assertNotIn('系统组合了', str(st.caption.call_args_list))

    @patch('frontend.app.st')
    def test_limit_shows_explicit_partial_answer_not_fake_completion(self, st):
        result = self.result('max_steps')
        result['final_answer'] = 'Agent达到最大执行步数，已安全停止。'
        app.render_agent_result(result)
        st.success.assert_not_called()
        self.assertIn('汇总', str(st.warning.call_args_list))
        st.markdown.assert_any_call('动态规划与回溯矩阵')
        self.assertIn('未整合', str(st.caption.call_args_list))

    @patch('frontend.app.st')
    def test_failed_without_observations_does_not_claim_available_results(self, st):
        app.render_agent_result({'status': 'max_steps', 'tool_calls': []})
        self.assertIn('没有可展示', str(st.warning.call_args_list))
        st.success.assert_not_called()


class StreamlitResultRenderingTest(unittest.TestCase):
    def test_summary_is_visible_and_tool_answers_live_inside_closed_expander(self):
        import json
        from streamlit.testing.v1 import AppTest
        result = AgentResultPresentationTest().result()
        script = "from frontend.app import render_agent_result\nimport json\nrender_agent_result(json.loads(" + repr(json.dumps(result)) + "))"
        page = AppTest.from_string(script).run(timeout=15)
        self.assertFalse(page.exception)
        self.assertEqual(1, len(page.expander))
        self.assertFalse(page.expander[0].proto.expanded)
        self.assertIn('合并后的 Viterbi 解释', [element.value for element in page.markdown])
        self.assertIn('旧检索未找到', [element.value for element in page.expander[0].markdown])


if __name__ == '__main__':
    unittest.main()
