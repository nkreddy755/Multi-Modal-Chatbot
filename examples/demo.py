"""
demo.py
=======
A short, self-contained demonstration of the Multi-Modal Chatbot.

It generates a couple of synthetic test images with OpenCV (so the demo
needs no external image files), then shows the bot answering:

    1. a text-only message
    2. an image-only message
    3. a combined text + image message  <- the multi-modal case

Run from the project root:
    python examples/demo.py
"""

import os
import sys

import numpy as np

# Make the project root importable when run directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from chatbot import MultiModalChatbot


def make_synthetic_image(color=(120, 180, 90), size=224):
    """Create a simple solid-colour RGB image as a NumPy array."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = color
    return img


def main():
    print("Loading the chatbot (this loads NLP + CV models)...\n")
    bot = MultiModalChatbot(
        intents_path="data/intents.json",
        responses_path="data/responses.json",
    )

    # 1) Text only ------------------------------------------------------
    print("=" * 60)
    print("1) TEXT ONLY")
    reply = bot.respond(message="hello there!")
    print(f"User : hello there!")
    print(f"Bot  : {reply.text}")

    # 2) Image only -----------------------------------------------------
    print("=" * 60)
    print("2) IMAGE ONLY")
    img = make_synthetic_image()
    reply = bot.respond(image=img)
    print("User : <sent an image>")
    print(f"Bot  : {reply.text}")

    # 3) Multi-modal ----------------------------------------------------
    print("=" * 60)
    print("3) MULTI-MODAL (text + image)")
    reply = bot.respond(message="what is this?", image=img)
    print("User : what is this?  <+ image>")
    print(f"Bot  : {reply.text}")
    print(f"       context: {reply.context['modality']} / "
          f"{reply.context['intent']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
