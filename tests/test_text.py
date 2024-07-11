"""
Unit tests for the text processing layer.

These tests focus on behaviour that does not require the heavy CV stack:
preprocessing, intent detection and entity extraction.
"""

import os
import unittest

from chatbot.text_processor import TextProcessor, ensure_nltk_resources

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "intents.json")


class TestTextProcessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_nltk_resources()
        cls.tp = TextProcessor(intents_path=DATA)

    def test_preprocess_removes_stopwords_and_punctuation(self):
        tokens = self.tp.preprocess("Hello, how are you doing today?")
        self.assertNotIn("how", tokens)   # stop word removed
        self.assertNotIn(",", tokens)     # punctuation removed
        self.assertIn("hello", tokens)

    def test_greeting_intent(self):
        result = self.tp.analyse("hello there")
        self.assertEqual(result.intent, "greeting")

    def test_goodbye_intent(self):
        result = self.tp.analyse("ok bye now")
        self.assertEqual(result.intent, "goodbye")

    def test_fallback_for_gibberish(self):
        result = self.tp.analyse("asdkfj qweoiru zxcv")
        self.assertEqual(result.intent, "fallback")

    def test_understanding_is_serialisable(self):
        result = self.tp.analyse("thank you so much")
        d = result.to_dict()
        self.assertIn("intent", d)
        self.assertIn("confidence", d)


if __name__ == "__main__":
    unittest.main()
