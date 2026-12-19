"""Language ID limited to vi / en (lingua-py)."""
from lingua import Language, LanguageDetectorBuilder

_detector = LanguageDetectorBuilder.from_languages(Language.VIETNAMESE, Language.ENGLISH).build()


def detect(text: str) -> str:
    lang = _detector.detect_language_of(text)
    return "vi" if lang == Language.VIETNAMESE else "en"
