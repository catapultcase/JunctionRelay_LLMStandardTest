import glob
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import gpqa


class AnswerExtraction(unittest.TestCase):
    def check(self, text, letter, path):
        self.assertEqual(gpqa.picked(text), letter)
        self.assertEqual(gpqa._pick(text), (letter, path))

    def test_bold_final_answer_beats_earlier_reasoning(self):
        self.check('The tempting answer D is wrong.\n\nAnswer: **C**', 'C', 'answer-line')

    def test_follow_up_text_does_not_override_the_answer_line(self):
        self.check('Answer: C\n\nTo answer a follow-up: none needed.', 'C', 'answer-line')

    def test_markdown_and_parentheses_are_stripped(self):
        self.check('**Answer: D**', 'D', 'answer-line')
        self.check('- Answer: `B`', 'B', 'answer-line')
        self.check('Answer: (A)', 'A', 'answer-line')

    def test_the_last_answer_line_wins(self):
        self.check('Answer: A\n\nOn reflection.\n\nAnswer: D', 'D', 'answer-line')

    def test_an_answer_mentioned_in_reasoning_does_not_count(self):
        self.check('Answer: C\n\nThe answer: D is wrong.', 'C', 'answer-line')

    def test_final_answer_prefix_is_accepted(self):
        self.check('Final Answer: **B**', 'B', 'answer-line')

    def test_letter_is_case_sensitive(self):
        self.check('Answer: c', None, None)
        self.check('The answer a is wrong.', None, None)

    def test_falls_back_to_the_last_bare_capital(self):
        self.check('I think C is right.', 'C', 'bare-letter')
        self.check('A or B or C', 'C', 'bare-letter')
        self.check('answer: c, so D', 'D', 'bare-letter')

    def test_nothing_to_pick(self):
        self.check('I cannot answer this.', None, None)


class Transcript(unittest.TestCase):
    def test_transcript_records_which_path_was_taken(self):
        row = {"Record ID": "rec-1", "Question": "Q?",
               "Correct Answer": "right", "Incorrect Answer 1": "wrong1",
               "Incorrect Answer 2": "wrong2", "Incorrect Answer 3": "wrong3",
               "High-level domain": "Physics (general)"}
        reply = {"content": "Answer: A", "finish_reason": "stop"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(gpqa, "HERE", tmp), \
                 mock.patch.object(gpqa, "fetch", return_value=[row]), \
                 mock.patch.object(gpqa, "TARGETS", {"fake": {"machine": "M"}}), \
                 mock.patch.object(gpqa, "ask_target", return_value=reply), \
                 mock.patch.object(sys, "argv", ["gpqa.py", "--target", "fake",
                                                 "--models", "m", "--dry-run"]):
                gpqa.main()
            paths = glob.glob(os.path.join(tmp, "results", "gpqa_fake_m_*.json"))
            self.assertEqual(len(paths), 1)
            with open(paths[0]) as f:
                case = json.load(f)["cases"][0]
        self.assertEqual(case["answer_path"], "answer-line")


if __name__ == "__main__":
    unittest.main()
