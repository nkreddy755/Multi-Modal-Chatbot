"""
chatbot.py
==========
The top-level orchestrator that ties every component together.

    TextProcessor  ─┐
                    ├─► FusionEngine ─► ResponseGenerator ─► reply
    ImageProcessor ─┘

A single public method, `respond()`, accepts an optional text message and an
optional image and returns both the reply string and a rich debug payload so
callers (CLI / web app) can show what the bot "understood".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union, Dict

import numpy as np

from .text_processor import TextProcessor, TextUnderstanding
from .image_processor import ImageProcessor, ImageUnderstanding
from .fusion import FusionEngine, FusedContext
from .response_generator import ResponseGenerator


@dataclass
class BotReply:
    text: str
    context: Dict

    def __str__(self) -> str:  # pragma: no cover
        return self.text


class MultiModalChatbot:
    def __init__(
        self,
        intents_path: str = "data/intents.json",
        responses_path: str = "data/responses.json",
        spacy_model: str = "en_core_web_sm",
        lazy_vision: bool = True,
    ) -> None:
        self.text_processor = TextProcessor(
            intents_path=intents_path, spacy_model=spacy_model
        )
        self.image_processor = ImageProcessor()
        self.fusion = FusionEngine()
        self.responder = ResponseGenerator(responses_path)
        # When lazy_vision is True the CNN weights load only on first image.
        if not lazy_vision:
            self.image_processor._ensure_model()

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #
    def respond(
        self,
        message: Optional[str] = None,
        image: Optional[Union[str, bytes, np.ndarray]] = None,
    ) -> BotReply:
        if not message and image is None:
            return BotReply(
                text="Send me a message, a picture, or both and I'll help!",
                context={"modality": "none"},
            )

        text_result: Optional[TextUnderstanding] = None
        image_result: Optional[ImageUnderstanding] = None

        if message:
            text_result = self.text_processor.analyse(message)
        if image is not None:
            image_result = self.image_processor.analyse(image)

        context: FusedContext = self.fusion.fuse(text_result, image_result)
        reply_text = self.responder.generate(context)

        return BotReply(text=reply_text, context=context.to_dict())
