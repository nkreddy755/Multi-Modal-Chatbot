"""
app.py
======
A small Flask web app that puts a friendly chat UI in front of the
Multi-Modal Chatbot. Users can type a message and optionally attach an
image; the server runs both through the bot and returns the reply as JSON.

Run with:
    python app.py
then open http://127.0.0.1:5000 in your browser.
"""

from __future__ import annotations

import os

from flask import Flask, render_template, request, jsonify

from chatbot import MultiModalChatbot

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload cap

# Build the bot once at start-up (CNN weights load lazily on first image).
bot = MultiModalChatbot(
    intents_path="data/intents.json",
    responses_path="data/responses.json",
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    message = request.form.get("message", "").strip() or None
    image_bytes = None

    if "image" in request.files:
        file = request.files["image"]
        if file and file.filename:
            image_bytes = file.read()

    if not message and image_bytes is None:
        return jsonify({"reply": "Send a message or an image!", "context": {}})

    try:
        reply = bot.respond(message=message, image=image_bytes)
    except Exception as exc:  # pragma: no cover
        return jsonify(
            {"reply": f"Something went wrong: {exc}", "context": {}}
        ), 500

    return jsonify({"reply": reply.text, "context": reply.context})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
