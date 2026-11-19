import re
from typing import List, Dict, Set

# Comprehensive English stop words list
STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can't",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
    "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his",
    "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of",
    "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", "than",
    "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's", "these",
    "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
    "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom",
    "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves", "re", "fw", "fwd", "hi", "hello", "thanks", "regards",
    "best", "please", "let", "know", "dear", "sincerely", "email", "sent"
}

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

def tokenize_and_filter(text: str, min_len: int = 3) -> List[str]:
    """
    Tokenizes text into words and removes stop words.
    """
    tokens = re.findall(r'\b[a-zA-Z]{' + str(min_len) + r',}\b', text.lower())
    return [t for t in tokens if t not in STOP_WORDS]

def extract_keywords(text: str, top_k: int = 5) -> List[str]:
    """
    Extracts top frequent keywords from clean text.
    """
    tokens = tokenize_and_filter(text)
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    sorted_tokens = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [item[0] for item in sorted_tokens[:top_k]]
