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


if __name__ == "__main__":
    unittest.main()
