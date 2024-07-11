# 🤖 Multi-Modal Chatbot

> A chatbot that understands **text and images at the same time** — send a photo, ask a question about it, and get a relevant answer.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![spaCy](https://img.shields.io/badge/spaCy-3.x-09a3d5.svg)](https://spacy.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## ✨ Overview

Most chatbots only read text. **This one reads your words *and* looks at your pictures**, then blends both signals to produce a smarter reply.

For example, a user can upload a photo of a dog and type *"what is this?"* — the chatbot recognises the animal in the image with a Convolutional Neural Network (CNN), understands the question with NLP, and combines the two to answer.

The project was built and tested across many different conversation scenarios and image types, with errors fixed along the way to keep replies accurate and helpful in a wide variety of situations.

---

## 🧠 How It Works

```
        ┌────────────────────┐
  text  │   TextProcessor    │  NLTK  → tokenize / lemmatize / stop-words
 ─────► │  (NLTK + spaCy)    │  spaCy → intent + named entities
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │   FusionEngine     │  cross-references both modalities
        └─────────┬──────────┘
                  ▲
                  │
        ┌─────────┴──────────┐
 image  │  ImageProcessor    │  OpenCV     → load / resize / colour cues
 ─────► │ (OpenCV + CNN)     │  TensorFlow → MobileNetV2 object recognition
        └────────────────────┘
                  │
                  ▼
        ┌────────────────────┐
        │ ResponseGenerator  │  builds a reply that reflects text + image
        └────────────────────┘
```

| Stage | Library | Role |
|-------|---------|------|
| Text understanding | **NLTK** | Tokenization, lemmatization, stop-word removal |
| Text understanding | **spaCy** | Intent detection (semantic similarity) + entity recognition |
| Image understanding | **OpenCV** | Decoding, resizing, brightness & colour cues |
| Image understanding | **TensorFlow / CNN** | MobileNetV2 (ImageNet) object recognition |
| Fusion | *custom* | Merges both modalities into one context |
| Response | *custom* | Template-driven, data-backed reply generation |

---

## 📁 Project Structure

```
multimodal-chatbot/
├── chatbot/                  # Core package
│   ├── __init__.py
│   ├── text_processor.py     # NLTK + spaCy NLU
│   ├── image_processor.py    # OpenCV + TensorFlow CNN
│   ├── fusion.py             # Multi-modal fusion layer
│   ├── response_generator.py # Reply generation
│   └── chatbot.py            # Orchestrator (MultiModalChatbot)
├── data/
│   ├── intents.json          # Intent patterns
│   └── responses.json        # Reply templates
├── templates/index.html      # Web chat UI
├── static/style.css          # Web UI styling
├── tests/                    # Unit tests
│   ├── test_text.py
│   └── test_fusion.py
├── examples/demo.py          # Runnable end-to-end demo
├── app.py                    # Flask web app
├── cli.py                    # Command-line interface
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/multimodal-chatbot.git
cd multimodal-chatbot
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> 💡 On the **first image** you send, TensorFlow downloads the MobileNetV2 weights (~14 MB). NLTK corpora download automatically the first time too.

---

## 💬 Usage

### Option A — Web interface (recommended)

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Type a message, click **➕** to attach an image, and hit **Send**.

### Option B — Command line (interactive)

```bash
python cli.py
```

Inside the session:

```
You: hello
Bot: Hello! Send me a message, a picture, or both and I'll do my best to help.

You: /image samples/dog.jpg what is this?
Bot: Looking at your picture, I'm most confident it's a golden retriever (~88% sure)...
```

### Option C — Command line (one-shot)

```bash
python cli.py --image path/to/photo.jpg --message "what is this?"
```

### Option D — Run the demo

```bash
python examples/demo.py
```

### Option E — Use it in your own code

```python
from chatbot import MultiModalChatbot

bot = MultiModalChatbot()

# Text only
print(bot.respond(message="hi there").text)

# Image only
print(bot.respond(image="cat.jpg").text)

# Multi-modal: text + image together
reply = bot.respond(message="what kind of animal is this?", image="cat.jpg")
print(reply.text)
print(reply.context)   # what the bot understood (intent, labels, etc.)
```

---

## 🧪 Running the Tests

```bash
python -m unittest discover -s tests -v
```

The test suite covers text preprocessing, intent detection, the fusion logic, and response generation.

---

## 🔧 Extending the Bot

- **Add new intents / replies** — edit `data/intents.json` and `data/responses.json`. No retraining required.
- **Swap the vision model** — `ImageProcessor` uses MobileNetV2; replace it with ResNet50, EfficientNet, or a custom-trained CNN in `chatbot/image_processor.py`.
- **Improve intent detection** — install a spaCy model with word vectors (e.g. `en_core_web_md`) for stronger semantic matching.

---

## 🛠️ Tech Stack

`Python` · `NLTK` · `spaCy` · `TensorFlow / Keras (CNN)` · `OpenCV` · `Flask` · `NumPy`

---

## 📋 Requirements

- Python 3.9+
- ~200 MB free disk for TensorFlow + model weights
- See [`requirements.txt`](requirements.txt) for exact package versions

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## 🙌 Acknowledgements

- [MobileNetV2](https://arxiv.org/abs/1801.04381) pre-trained on ImageNet
- [spaCy](https://spacy.io/) and [NLTK](https://www.nltk.org/) for natural-language processing
- [OpenCV](https://opencv.org/) for image handling

---

<p align="center">Built with Python · NLTK · spaCy · CNN · OpenCV · TensorFlow</p>
