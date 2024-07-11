"""
cli.py
======
Interactive command-line interface for the Multi-Modal Chatbot.

Usage
-----
    python cli.py                       # start an interactive chat session
    python cli.py --image cat.jpg       # analyse a single image and exit
    python cli.py --image cat.jpg --message "what is this?"

Inside the interactive session you can attach an image to your next message
by typing:

    /image path/to/file.jpg   your question here

Type /quit to leave.
"""

from __future__ import annotations

import argparse
import os
import sys

from chatbot import MultiModalChatbot


BANNER = r"""
 __  __       _ _   _   __  __           _       _
|  \/  |_   _| | |_(_) |  \/  | ___   __| | __ _| |
| |\/| | | | | | __| | | |\/| |/ _ \ / _` |/ _` | |
| |  | | |_| | | |_| | | |  | | (_) | (_| | (_| | |
|_|  |_|\__,_|_|\__|_| |_|  |_|\___/ \__,_|\__,_|_|
                Multi-Modal Chatbot  (text + images)
"""


def _print_reply(reply) -> None:
    print(f"\nBot: {reply.text}")
    ctx = reply.context
    if ctx.get("modality") != "none":
        modality = ctx.get("modality")
        intent = ctx.get("intent")
        print(f"     [debug] modality={modality} intent={intent}", end="")
        if ctx.get("image_label"):
            print(
                f" image={ctx['image_label']} "
                f"({ctx['image_confidence'] * 100:.0f}%)",
                end="",
            )
        print()


def run_single(bot: MultiModalChatbot, message, image) -> None:
    if image and not os.path.exists(image):
        print(f"Error: image not found -> {image}")
        sys.exit(1)
    reply = bot.respond(message=message, image=image)
    _print_reply(reply)


def run_interactive(bot: MultiModalChatbot) -> None:
    print(BANNER)
    print("Type a message, '/image <path> <question>' to send a picture, "
          "or '/quit' to exit.\n")
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user:
            continue
        if user.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Bot: Goodbye!")
            break

        image_path = None
        message = user
        if user.startswith("/image"):
            parts = user.split(maxsplit=2)
            if len(parts) < 2:
                print("Bot: Usage -> /image <path> [question]")
                continue
            image_path = parts[1]
            message = parts[2] if len(parts) > 2 else None
            if not os.path.exists(image_path):
                print(f"Bot: I can't find that image: {image_path}")
                continue

        reply = bot.respond(message=message, image=image_path)
        _print_reply(reply)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Modal Chatbot CLI")
    parser.add_argument("--message", "-m", help="A text message to send.")
    parser.add_argument("--image", "-i", help="Path to an image to analyse.")
    parser.add_argument(
        "--intents", default="data/intents.json", help="Path to intents.json"
    )
    parser.add_argument(
        "--responses",
        default="data/responses.json",
        help="Path to responses.json",
    )
    args = parser.parse_args()

    bot = MultiModalChatbot(
        intents_path=args.intents, responses_path=args.responses
    )

    if args.message or args.image:
        run_single(bot, args.message, args.image)
    else:
        run_interactive(bot)


if __name__ == "__main__":
    main()
