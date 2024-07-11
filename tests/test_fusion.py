"""
Unit tests for the fusion + response layers.

We construct lightweight understanding objects by hand so these tests run
fast and do not need TensorFlow or spaCy models.
"""

import os
import unittest

from chatbot.fusion import FusionEngine
from chatbot.text_processor import TextUnderstanding
from chatbot.image_processor import ImageUnderstanding
from chatbot.response_generator import ResponseGenerator

RESP = os.path.join(os.path.dirname(__file__), "..", "data", "responses.json")


def make_text(intent="greeting", conf=0.9):
    return TextUnderstanding(
        raw="hi", cleaned_tokens=["hi"], intent=intent, confidence=conf
    )


def make_image(label="golden retriever", conf=0.88):
    return ImageUnderstanding(
        labels=[{"label": label, "confidence": conf}],
        top_label=label,
        top_confidence=conf,
        width=224,
        height=224,
        brightness=120.0,
        dominant_color=(180, 150, 90),
    )


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.engine = FusionEngine()

    def test_text_only_modality(self):
        ctx = self.engine.fuse(text=make_text(), image=None)
        self.assertEqual(ctx.modality, "text")

    def test_image_only_modality(self):
        ctx = self.engine.fuse(text=None, image=make_image())
        self.assertEqual(ctx.modality, "image")

    def test_multimodal_modality(self):
        ctx = self.engine.fuse(text=make_text(), image=make_image())
        self.assertEqual(ctx.modality, "multimodal")

    def test_cross_reference_promotes_intent(self):
        ctx = self.engine.fuse(
            text=make_text(intent="fallback", conf=0.1), image=make_image()
        )
        # An attached image should turn an ambiguous question into an
        # image_question.
        self.assertEqual(ctx.intent, "image_question")


class TestResponseGenerator(unittest.TestCase):
    def setUp(self):
        self.engine = FusionEngine()
        self.gen = ResponseGenerator(RESP)

    def test_multimodal_reply_mentions_label(self):
        ctx = self.engine.fuse(
            text=make_text(intent="image_question"), image=make_image()
        )
        reply = self.gen.generate(ctx)
        self.assertIn("golden retriever", reply)

    def test_image_only_reply(self):
        ctx = self.engine.fuse(text=None, image=make_image())
        reply = self.gen.generate(ctx)
        self.assertIn("golden retriever", reply)

    def test_text_reply_nonempty(self):
        ctx = self.engine.fuse(text=make_text(intent="greeting"), image=None)
        reply = self.gen.generate(ctx)
        self.assertTrue(len(reply) > 0)


if __name__ == "__main__":
    unittest.main()
