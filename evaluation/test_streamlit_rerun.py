import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitRerunTest(unittest.TestCase):
    def test_original_frontend_renders_after_repeated_reruns(self):
        app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30)

        for run_number in range(1, 4):
            app.run()

            self.assertEqual(
                [],
                list(app.exception),
                f"Streamlit run {run_number} raised an exception",
            )
            self.assertEqual(
                ["NLP 课程 Graph-RAG 智能教学助手"],
                [title.value for title in app.title],
                f"Streamlit run {run_number} rendered a blank page",
            )
            self.assertIn(
                "课程资料准备",
                [header.value for header in app.header],
                f"Streamlit run {run_number} did not render the sidebar",
            )

    def test_learning_agent_panel_explains_waiting_and_result_location(self):
        app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30)

        app.run()
        app.radio[0].set_value("学习Agent").run()

        self.assertEqual([], list(app.exception))
        self.assertTrue(
            any("提交后通常需要20–60秒" in caption.value for caption in app.caption),
            "Learning Agent panel did not explain the expected wait",
        )
        self.assertIn("运行学习Agent", [button.label for button in app.button])

    def test_learning_agent_hides_internal_review_and_trace_from_students(self):
        app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30)

        app.run()
        app.session_state["learning_agent_result"] = {
            "status": "needs_revision",
            "final_answer": "请先准备课程资料，再继续完成学习目标。",
            "next_actions": ["上传课程PDF"],
            "attempt_count": 2,
            "review": {
                "verdict": "revise",
                "goal_completion": 0.5,
                "grounding": 0.5,
                "tool_reliability": 0.0,
                "issues": ["工具调用失败"],
            },
            "tool_calls": [{
                "attempt": 1,
                "step": 1,
                "tool": "course_qa",
                "status": "error",
                "error": "索引未构建",
            }],
            "trace": [{"step": 1, "phase": "tool", "detail": "failed"}],
        }
        app.radio[0].set_value("学习Agent").run()

        visible_text = "\n".join(
            [item.value for item in app.markdown]
            + [item.value for item in app.info]
            + [item.value for item in app.warning]
            + [item.value for item in app.caption]
        )
        self.assertIn("请先准备课程资料", visible_text)
        self.assertNotIn("评测/反思Agent", visible_text)
        self.assertNotIn("Tool Calling轨迹", visible_text)
        self.assertNotIn("Planner–Executor完整Trace", visible_text)
        self.assertEqual([], list(app.metric))


if __name__ == "__main__":
    unittest.main()
