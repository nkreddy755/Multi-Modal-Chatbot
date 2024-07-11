"""
text_processor.py
=================
Natural-language understanding for the multi-modal chatbot.

Uses:
    * NLTK  -> tokenization, lemmatization, stop-word removal
    * spaCy -> named-entity recognition + semantic similarity

The processor turns a raw user message into a structured object containing
the detected intent, extracted entities and a cleaned token list that the
fusion layer can combine with image information.
"""

from __future__ import annotations

import json
import os
import string
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# spaCy is imported lazily inside TextProcessor so the module can still be
# imported (e.g. for unit tests) on machines where the model isn't present.


# --------------------------------------------------------------------------- #
#  One-time NLTK resource bootstrap
# --------------------------------------------------------------------------- #
def ensure_nltk_resources() -> None:
    """Download the small NLTK corpora we depend on, only if missing."""
    required = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, pkg in required.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@dataclass
class TextUnderstanding:
    """Structured result of analysing a single text message."""

    raw: str
    cleaned_tokens: List[str] = field(default_factory=list)
    intent: str = "fallback"
    confidence: float = 0.0
    entities: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "raw": self.raw,
            "cleaned_tokens": self.cleaned_tokens,
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "entities": self.entities,
        }


class TextProcessor:
    """Performs intent detection and entity extraction on text input."""

    def __init__(
        self,
        intents_path: str,
        spacy_model: str = "en_core_web_sm",
        confidence_threshold: float = 0.30,
    ) -> None:
        ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))
        self.confidence_threshold = confidence_threshold
        self.intents = self._load_intents(intents_path)
        self.nlp = self._load_spacy(spacy_model)

        # Pre-compute a spaCy doc for every training pattern so similarity
        # comparisons at run-time are fast.
        self._pattern_docs = self._build_pattern_index()

    # ------------------------------------------------------------------ #
    #  Loading helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_intents(path: str) -> List[Dict]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Intents file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)["intents"]

    @staticmethod
    def _load_spacy(model_name: str):
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "spaCy is not installed. Run: pip install spacy"
            ) from exc
        try:
            return spacy.load(model_name)
        except OSError:
            # Model not downloaded — fall back to a blank English pipeline so
            # the chatbot still runs (similarity will be weaker).
            print(
                f"[TextProcessor] spaCy model '{model_name}' not found. "
                f"Run: python -m spacy download {model_name}\n"
                f"Falling back to a blank pipeline for now."
            )
            import spacy

            return spacy.blank("en")

    def _build_pattern_index(self) -> Dict[str, List]:
        index: Dict[str, List] = {}
        for intent in self.intents:
            docs = [self.nlp(p.lower()) for p in intent["patterns"]]
            index[intent["tag"]] = docs
        return index

    # ------------------------------------------------------------------ #
    #  Core NLP
    # ------------------------------------------------------------------ #
    def preprocess(self, text: str) -> List[str]:
        """Tokenize, lower-case, strip punctuation/stop-words, lemmatize."""
        tokens = word_tokenize(text.lower())
        cleaned = []
        for tok in tokens:
            if tok in string.punctuation:
                continue
            if tok in self.stop_words:
                continue
            if not tok.isalnum():
                continue
            cleaned.append(self.lemmatizer.lemmatize(tok))
        return cleaned

    def extract_entities(self, text: str) -> Dict[str, str]:
        """Return a {entity_text: entity_label} map using spaCy NER."""
        doc = self.nlp(text)
        return {ent.text: ent.label_ for ent in doc.ents}

    def detect_intent(self, text: str) -> (str, float):
        """
        Score the message against every intent's patterns.

        Strategy:
            1. spaCy vector similarity (if the model has word vectors)
            2. token-overlap Jaccard similarity as a robust fallback
        The best-scoring intent wins, subject to a confidence threshold.
        """
        user_doc = self.nlp(text.lower())
        user_tokens = set(self.preprocess(text))

        best_tag = "fallback"
        best_score = 0.0

        for tag, pattern_docs in self._pattern_docs.items():
            for p_doc in pattern_docs:
                score = self._similarity(user_doc, p_doc, user_tokens)
                if score > best_score:
                    best_score = score
                    best_tag = tag

        if best_score < self.confidence_threshold:
            return "fallback", best_score
        return best_tag, best_score

    def _similarity(self, user_doc, pattern_doc, user_tokens: set) -> float:
        """Blend vector similarity with token overlap for robustness."""
        vector_sim = 0.0
        if user_doc.vector_norm and pattern_doc.vector_norm:
            vector_sim = user_doc.similarity(pattern_doc)

        pattern_tokens = {
            (t.lemma_ or t.text).lower() for t in pattern_doc if t.is_alpha
        }
        overlap = 0.0
        if pattern_tokens or user_tokens:
            union = user_tokens | pattern_tokens
            inter = user_tokens & pattern_tokens
            overlap = len(inter) / len(union) if union else 0.0

        # Weight overlap higher when no vectors are available.
        if vector_sim:
            return 0.6 * vector_sim + 0.4 * overlap
        return overlap

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #
    def analyse(self, text: str) -> TextUnderstanding:
        intent, confidence = self.detect_intent(text)
        return TextUnderstanding(
            raw=text,
            cleaned_tokens=self.preprocess(text),
            intent=intent,
            confidence=confidence,
            entities=self.extract_entities(text),
        )
