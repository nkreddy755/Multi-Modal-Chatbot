"""
fusion.py
=========
The multi-modal fusion layer.

This is the component that makes the chatbot "multi-modal": it takes the
structured output of the text processor (intent + entities) and the image
processor (CNN labels + visual cues) and merges them into a single combined
context object. The response generator then uses this context to produce a
reply that reflects *both* what the user typed and what is in their picture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .text_processor import TextUnderstanding
from .image_processor import ImageUnderstanding


@dataclass
class FusedContext:
    """Unified view of a multi-modal turn."""

    has_text: bool = False
    has_image: bool = False
    intent: str = "fallback"
    text_confidence: float = 0.0
    entities: Dict[str, str] = field(default_factory=dict)
    image_label: Optional[str] = None
    image_confidence: float = 0.0
    image_labels: List[Dict[str, float]] = field(default_factory=list)
    visual_cues: Dict = field(default_factory=dict)
    modality: str = "none"          # "text" | "image" | "multimodal"

    def to_dict(self) -> Dict:
        return {
            "modality": self.modality,
            "intent": self.intent,
            "text_confidence": round(self.text_confidence, 3),
            "entities": self.entities,
            "image_label": self.image_label,
            "image_confidence": round(self.image_confidence, 3),
            "image_labels": self.image_labels,
            "visual_cues": self.visual_cues,
        }


class FusionEngine:
    """Combines text and image understanding into a single context."""

    def fuse(
        self,
        text: Optional[TextUnderstanding] = None,
        image: Optional[ImageUnderstanding] = None,
    ) -> FusedContext:
        ctx = FusedContext()

        if text is not None:
            ctx.has_text = True
            ctx.intent = text.intent
            ctx.text_confidence = text.confidence
            ctx.entities = text.entities

        if image is not None:
            ctx.has_image = True
            ctx.image_label = image.top_label
            ctx.image_confidence = image.top_confidence
            ctx.image_labels = image.labels
            ctx.visual_cues = {
                "width": image.width,
                "height": image.height,
                "brightness": image.brightness,
                "dominant_color": image.dominant_color,
            }

        # Decide the overall modality of this turn.
        if ctx.has_text and ctx.has_image:
            ctx.modality = "multimodal"
            ctx = self._cross_reference(ctx)
        elif ctx.has_text:
            ctx.modality = "text"
        elif ctx.has_image:
            ctx.modality = "image"

        return ctx

    # ------------------------------------------------------------------ #
    #  Cross-referencing logic
    # ------------------------------------------------------------------ #
    def _cross_reference(self, ctx: FusedContext) -> FusedContext:
        """
        When both modalities are present we can be smarter.

        Example: if the user asks "what is this?" (intent = identify_object)
        and an image is attached, we boost confidence because the image
        clearly supplies the missing object the question refers to.
        """
        object_seeking_intents = {
            "identify_object",
            "describe_image",
            "image_question",
            "fallback",
        }
        if ctx.intent in object_seeking_intents and ctx.image_label:
            # The picture resolves an otherwise ambiguous question.
            ctx.intent = "image_question"
            ctx.text_confidence = max(ctx.text_confidence, ctx.image_confidence)
        return ctx
