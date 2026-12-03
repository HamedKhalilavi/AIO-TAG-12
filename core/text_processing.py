import re
from collections import Counter
from functools import lru_cache

from nltk.corpus import stopwords


VECTORIZER_TOKEN_PATTERN = r"(?u)\b\w\w+\b"


@lru_cache(maxsize=1)
def english_stop_words() -> frozenset[str]:
    """Load the NLTK English corpus and normalize its words for the vectorizers."""
    try:
        words = stopwords.words("english")
    except LookupError as exc:
        raise ValueError(
            "Install the NLTK stopwords corpus with python -m nltk.downloader -q stopwords."
        ) from exc
    return frozenset(
        token
        for word in words
        for token in re.findall(VECTORIZER_TOKEN_PATTERN, word.lower())
    )


def clean_email_text(raw_text: str) -> str:
    """
    Cleans raw email content:
    - Strips quote markers ('>')
    - Removes email forwarding/reply headers
    - Removes URLs and file attachments indicators
    - Collapses consecutive whitespace
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""

    text = raw_text

    # Remove email reply quotes (lines starting with >)
    text = re.sub(r'^\s*>+.*$', '', text, flags=re.MULTILINE)

    # Remove "-----Original Message-----" blocks and forwarded header lines
    text = re.sub(r'-----Original Message-----[\s\S]*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'From:\s*.*?\nTo:\s*.*?\n', '', text, flags=re.IGNORECASE)
    text = re.sub(r'Sent:\s*.*?\nSubject:\s*.*?\n', '', text, flags=re.IGNORECASE)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove email addresses inside the body
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)

    # Remove common signoffs
    text = re.sub(r'(Best regards|Warm regards|Regards|Thanks and regards|Thanks|Sincerely)[\s\S]{0,50}$', '', text, flags=re.IGNORECASE)

    # Remove special characters but keep letters, numbers, and basic punctuation
    text = re.sub(r'[^\w\s.,;:?!-]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def tokenize_and_filter(text: str, min_len: int = 3) -> list[str]:
    """Extract words after removing English stopwords from the NLTK corpus."""
    stop_words = english_stop_words()
    return [
        token for token in re.findall(VECTORIZER_TOKEN_PATTERN, text.lower())
        if len(token) >= min_len and token not in stop_words
    ]


def extract_keywords(text: str, top_k: int = 5) -> list[str]:
    return [word for word, _ in Counter(tokenize_and_filter(text)).most_common(top_k)]
