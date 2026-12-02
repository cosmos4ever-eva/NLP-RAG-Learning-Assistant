import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_open_learning_ab import DATA, grade, validate


class OpenLearningTest(unittest.TestCase):
    def test_corrected_hmm_has_normalized_emissions_and_frozen_answers(self):
        emissions = {"A": (.6, .4, 0), "B": (.5, .1, .4)}
        transitions = {"AA": .1, "AB": .9, "BA": .9, "BB": .1}
        for distribution in emissions.values():
            self.assertAlmostEqual(sum(distribution), 1)
        paths = {a+b: .5 * emissions[a][0] * transitions[a+b] * emissions[b][1]
                 for a in emissions for b in emissions}
        for key, expected in {"AA": .012, "AB": .027, "BA": .09, "BB": .0025}.items():
            self.assertAlmostEqual(paths[key], expected)
        self.assertAlmostEqual(sum(paths.values()), .1315)
        self.assertEqual(max(paths, key=paths.get), "BA")

    def test_exam_requires_all_three_nonempty_answers(self):
        for answers in ({"Q1": "text"}, {"Q1": "a", "Q2": "b", "Q3": ""}):
            with self.assertRaises(ValueError):
                validate(answers, "exam")

    def test_burden_does_not_accept_boolean_or_out_of_range(self):
        for burden in (True, 0, 6):
            with self.assertRaises(ValueError):
                validate({"memory": "notes", "burden": burden}, "study")

    def test_judge_cannot_award_credit_using_invented_evidence(self):
        items = [{"id": i, "pass": False, "quote": ""} for i in range(1, 10)]
        items[0].update({"pass": True, "quote": "invented"})
        with tempfile.TemporaryDirectory() as folder, patch("run_open_learning_ab.call", return_value={"items": items}):
            with self.assertRaisesRegex(ValueError, "not verbatim"):
                grade(Path(folder), "judge", {"Q1": "actual", "Q2": "actual", "Q3": "actual"}, DATA["word2vec"])

    def test_judge_quote_must_come_from_corresponding_question(self):
        items = [{"id": i, "pass": False, "quote": ""} for i in range(1, 10)]
        items[0].update({"pass": True, "quote": "Q2 evidence"})
        with tempfile.TemporaryDirectory() as folder, patch("run_open_learning_ab.call", return_value={"items": items}):
            with self.assertRaisesRegex(ValueError, "not verbatim"):
                grade(Path(folder), "judge", {"Q1": "actual", "Q2": "Q2 evidence", "Q3": "actual"}, DATA["word2vec"])
