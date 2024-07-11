"""
Multi-Modal Chatbot
===================
A chatbot that understands text *and* images at the same time.

Public exports
--------------
    MultiModalChatbot  - the orchestrator you'll use in your own code
    BotReply           - the dataclass returned by `respond()`
"""

from .chatbot import MultiModalChatbot, BotReply
from .text_processor import TextProcessor, TextUnderstanding
from .image_processor import ImageProcessor, ImageUnderstanding
from .fusion import FusionEngine, FusedContext
from .response_generator import ResponseGenerator

__version__ = "1.0.0"
__all__ = [
    "MultiModalChatbot",
    "BotReply",
    "TextProcessor",
    "TextUnderstanding",
    "ImageProcessor",
    "ImageUnderstanding",
    "FusionEngine",
    "FusedContext",
    "ResponseGenerator",
]
