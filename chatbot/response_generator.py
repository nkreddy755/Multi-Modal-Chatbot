"""
response_generator.py
=====================
Turns a FusedContext into a natural-language reply.

The generator is template-driven and data-backed (responses live in
data/responses.json), which keeps replies predictable and easy to extend
without retraining anything. It handles three cases:

    * text-only      -> answer based on detected intent
    * image-only     -> describe what the CNN sees
    * multi-modal    -> weave the picture content into the answer

The multi-modal branch is the heart of the project: it references the
recognised object when responding to the user's question.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List

from .fusion import FusedContext


class ResponseGenerator:
    def __init__(self, responses_path: str) -> None:
        self.templates = self._load(responses_path)

    @staticmethod
    def _load(path: str) -> Dict[str, List[str]]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Responses file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)["responses"]

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    def _pick(self, intent: str) -> str:
        options = self.templates.get(intent) or self.templates["fallback"]
        return random.choice(options)

    @staticmethod
    def _format_labels(labels: List[Dict[str, float]]) -> str:
        parts = [
            f"{l['label']} ({l['confidence'] * 100:.0f}%)" for l in labels[:3]
        ]
        return ", ".join(parts)

    @staticmethod
    def _brightness_word(brightness: float) -> str:
        if brightness < 60:
            return "quite dark"
        if brightness < 130:
            return "moderately lit"
        return "bright"

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    def generate(self, ctx: FusedContext) -> str:
        if ctx.modality == "multimodal":
            return self._multimodal_reply(ctx)
        if ctx.modality == "image":
            return self._image_reply(ctx)
        if ctx.modality == "text":
            return self._pick(ctx.intent)
        return self._pick("fallback")

    # ------------------------------------------------------------------ #
    #  Branch builders
    # ------------------------------------------------------------------ #
    def _image_reply(self, ctx: FusedContext) -> str:
        label = ctx.image_label
        conf = ctx.image_confidence * 100
        cues = ctx.visual_cues
        brightness = self._brightness_word(cues.get("brightness", 0))
        others = self._format_labels(ctx.image_labels)
        return (
            f"I can see this image looks like a **{label}** "
            f"(about {conf:.0f}% sure). The picture is {brightness}. "
            f"My top guesses are: {others}."
        )

    def _multimodal_reply(self, ctx: FusedContext) -> str:
        label = ctx.image_label
        conf = ctx.image_confidence * 100
        intent = ctx.intent

        # Intent-specific multi-modal phrasing.
        if intent in ("image_question", "identify_object", "describe_image"):
            base = self._pick("image_question")
            return base.format(
                label=label,
                confidence=f"{conf:.0f}",
                others=self._format_labels(ctx.image_labels),
            )

        # Generic case: answer the text intent but ground it in the image.
        text_reply = self._pick(intent)
        return (
            f"{text_reply} "
            f"(By the way, the image you sent looks like a **{label}**, "
            f"~{conf:.0f}% confidence.)"
        )
