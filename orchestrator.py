import os
import logging
from typing import Dict, Any

from modules.language_detector  import LanguageDetector
from modules.emotion_classifier import EmotionClassifier
from modules.intent_classifier  import IntentClassifier
from modules.translator         import Translator
from modules.rag_pipeline       import RAGPipeline

logger = logging.getLogger(__name__)

DIRECT_RESPONSES = {
    "greeting": (
        "Hello! I'm here to listen. Feel free to share what's on your mind — "
        "how are you feeling today?"
    ),
    "goodbye": (
        "Take care of yourself. I'm here whenever you need to talk."
    ),
    "gratitude": (
        "You're welcome — I'm really glad I could help. "
        "Remember, reaching out is always a sign of strength."
    ),
    "out_of_scope": (
        "I'm a mental health support assistant, so I'm best suited for questions "
        "about emotions, stress, anxiety, and wellbeing. "
        "Is there something along those lines I can help with?"
    ),
}


class Orchestrator:
    def __init__(self, groq_api_key=None, qdrant_url=None, qdrant_api_key=None):
        self.groq_api_key   = groq_api_key   or os.getenv("GROQ_API_KEY", "")
        self.qdrant_url     = qdrant_url     or os.getenv("QDRANT_URL", "")
        self.qdrant_api_key = qdrant_api_key or os.getenv("QDRANT_API_KEY", "")

        self.lang_detector = None
        self.translator    = None
        self.emotion_clf   = None
        self.intent_clf    = None
        self.rag           = None
        self._ready        = False

    def _setup(self):
        if self._ready:
            return

        logger.info("Loading modules...")

        self.lang_detector = LanguageDetector()
        self.translator    = Translator()
        self.emotion_clf   = EmotionClassifier()
        self.intent_clf    = IntentClassifier(groq_api_key=self.groq_api_key)

        if self.qdrant_url and self.qdrant_api_key and self.groq_api_key:
            self.rag = RAGPipeline(
                qdrant_url     = self.qdrant_url,
                qdrant_api_key = self.qdrant_api_key,
                groq_api_key   = self.groq_api_key,
            )
        else:
            logger.warning("RAG pipeline skipped — missing credentials in .env")

        self._ready = True
        logger.info("All modules loaded.")

    def chat(self, message: str) -> Dict[str, Any]:
        self._setup()

        if not message or not message.strip():
            return self._empty_response()

        # step 1 — detect language
        lang = self.lang_detector.predict(message)
        logger.info(f"Language: {lang['language']} ({lang['confidence']:.0%})")

        # step 2 — translate to english (needed for emotion classifier)
        translation = self.translator.translate(
            text             = message,
            source_lang      = lang["language"],
            source_lang_code = lang["code"],
        )
        english_text = translation["translated"]

        # step 3 — classify intent (on original message, groq handles all languages)
        intent_result = self.intent_clf.predict(message)
        intent        = intent_result["intent"]
        logger.info(f"Intent: {intent}")

        # step 4 — if not a mental health question, reply directly without RAG
        if intent != "asking_mental_health_question":
            return {
                "answer":      DIRECT_RESPONSES.get(intent, DIRECT_RESPONSES["out_of_scope"]),
                "language":    lang,
                "translation": translation,
                "intent":      intent_result,
                "emotion":     None,
                "sources":     [],
                "used_rag":    False,
            }

        # step 5 — classify emotion on the english version
        emotion = self.emotion_clf.predict(english_text)
        logger.info(f"Emotion: {emotion['emotion']} ({emotion['confidence']:.0%})")

        # step 6 — generate answer with RAG
        if self.rag is None:
            return {
                "answer":      "RAG pipeline is not configured. Please check your .env file.",
                "language":    lang,
                "translation": translation,
                "intent":      intent_result,
                "emotion":     emotion,
                "sources":     [],
                "used_rag":    False,
            }

        result = self.rag.ask(
            question      = message,
            emotion_tone  = emotion.get("tone", "Be warm and empathetic."),
            emotion_label = emotion.get("emotion", "neutral"),
            language      = lang["language"],
            language_code = lang["code"],
        )

        return {
            "answer":      result["answer"],
            "language":    lang,
            "translation": translation,
            "intent":      intent_result,
            "emotion":     emotion,
            "sources":     result.get("sources", []),
            "used_rag":    True,
        }

    def _empty_response(self):
        return {
            "answer":      "Please share what's on your mind.",
            "language":    {"language": "English", "code": "en", "confidence": 0.0},
            "translation": {"translated": "", "was_translated": False},
            "intent":      {"intent": "greeting", "confidence": "low"},
            "emotion":     None,
            "sources":     [],
            "used_rag":    False,
        }

    def health_check(self) -> Dict[str, Any]:
        return {
            "language_detector":  self.lang_detector is not None,
            "translator":         self.translator    is not None,
            "emotion_classifier": self.emotion_clf   is not None,
            "intent_classifier":  self.intent_clf    is not None,
            "rag_pipeline":       self.rag           is not None,
            "ready":              self._ready,
        }