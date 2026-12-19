"""Text preprocessing utilities for resume and job description matching."""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_NORMALIZATION_MAP: dict[str, str] = {
    "react.js": "react",
    "reactjs": "react",
    "vue.js": "vue",
    "vuejs": "vue",
    "angular.js": "angular",
    "angularjs": "angular",
    "next.js": "nextjs",
    "nuxt.js": "nuxtjs",
    "node.js": "nodejs",
    "express.js": "express",
    "expressjs": "express",
}


def normalize_text(text: str) -> str:
    """Lowercase text and apply common framework/tool normalizations."""
    lowered = text.lower()
    for variant, canonical in _NORMALIZATION_MAP.items():
        pattern = rf"(?<!\w){re.escape(variant)}(?!\w)"
        lowered = re.sub(pattern, canonical, lowered)
    return lowered


def remove_stopwords(text: str) -> str:
    """Remove English stopwords and extra whitespace from text."""
    tokens = re.findall(r"[a-z0-9\+\#\.]+", text.lower())
    filtered = [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return " ".join(filtered)


def preprocess_text(text: str) -> str:
    """Normalize text, remove stopwords, and return cleaned string."""
    if not text or not text.strip():
        return ""
    normalized = normalize_text(text)
    return remove_stopwords(normalized)
