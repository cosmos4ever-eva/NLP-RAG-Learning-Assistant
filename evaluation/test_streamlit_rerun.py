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

        self.assertEqual([], list(app.exception))
        self.assertIn("AI学习助手", [radio.value for radio in app.radio])
        self.assertTrue(
            any("提交后通常需要20–60秒" in caption.value for caption in app.caption),
            "Learning Agent panel did not explain the expected wait",
        )
        self.assertIn("为我安排这次学习", [button.label for button in app.button])

    def test_learning_agent_defaults_to_guided_onboarding_not_goal_prompt(self):
        app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30)

        app.run()

        self.assertEqual([], list(app.exception))
        self.assertIn("帮我决定怎么学", [radio.value for radio in app.radio])
        self.assertIn("为我安排这次学习", [button.label for button in app.button])
        self.assertNotIn("学习目标", [area.label for area in app.text_area])
        self.assertIn(
            "这次想学什么？（可不填）",
            [field.label for field in app.text_input],
        )
        self.assertNotIn(
            "有没有特别想学的知识点？",
            [field.label for field in app.selectbox],
        )

        recommendation = next(
            button for button in app.button
            if (button.key or "").startswith("guided_concept_")
        )
        recommended_concept = recommendation.label
        recommendation.click().run()
        guided_input = next(
            field for field in app.text_input
            if field.key == "guided_concept_input"
        )
        self.assertEqual(recommended_concept, guided_input.value)

        next(
            radio for radio in app.radio
            if "我有明确目标" in radio.options
        ).set_value("我有明确目标").run()

        self.assertIn("学习目标", [area.label for area in app.text_area])
        self.assertIn("按我的目标执行", [button.label for button in app.button])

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
        app.run()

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

    def test_compound_agent_result_hides_quiz_answers_and_links_to_specialized_tools(self):
        app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30)

        app.run()
        app.session_state["learning_agent_result"] = {
            "status": "completed",
            "final_answer": "题目已经生成，参考答案是 HIDDEN_ANSWER。",
            "next_actions": [],
            "tool_calls": [
                {
                    "attempt": 1,
                    "step": 1,
                    "tool": "course_qa",
                    "arguments": {"question": "Word2Vec和CBOW是什么关系？"},
                    "status": "success",
                    "observation": {"answer": "CBOW是Word2Vec的一种训练架构。", "sources": ["L4-2"]},
                },
                {
                    "attempt": 1,
                    "step": 2,
                    "tool": "generate_quiz",
                    "arguments": {"concept": "CBOW", "num_questions": 1},
                    "status": "success",
                    "observation": {
                        "concept": "CBOW",
                        "questions": [{
                            "id": 1,
                            "type": "short_answer",
                            "question": "CBOW根据什么预测目标词？",
                            "answer": "HIDDEN_ANSWER",
                            "explanation": "HIDDEN_EXPLANATION",
                            "source_chunk_ids": ["L4-2"],
                        }],
                    },
                },
            ],
            "trace": [],
        }
        app.run()

        visible_text = "\n".join(
            [item.value for item in app.markdown]
            + [item.value for item in app.info]
            + [item.value for item in app.success]
            + [item.value for item in app.caption]
        )
        button_labels = [button.label for button in app.button]
        self.assertNotIn("HIDDEN_ANSWER", visible_text)
        self.assertNotIn("HIDDEN_EXPLANATION", visible_text)
        self.assertIn("参考答案会在提交作答后显示", visible_text)
        self.assertIn("继续追问", button_labels)
        self.assertIn("开始答题", button_labels)

        next(button for button in app.button if button.label == "开始答题").click().run()

        self.assertEqual("专项工具", app.session_state["primary_navigation"])
        self.assertEqual("自动出题与答题", app.session_state["active_tool"])
        self.assertEqual("HIDDEN_ANSWER", app.session_state["latest_quiz"]["questions"][0]["answer"])


if __name__ == "__main__":
    unittest.main()
