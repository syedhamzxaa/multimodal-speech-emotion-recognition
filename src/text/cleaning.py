"""Light text cleaning for MELD transcripts.

We keep punctuation like ! and ? because it carries emotion.
The model's tokenizer handles lowercasing, so we do not do it here.
"""
import re


def fix_mojibake(text):
    """Repair text like 'Iâ\x80\x99m' (utf-8 bytes read as latin-1/cp1252).

    Some MELD transcripts contain this. If the text is already fine,
    re-encoding fails and we return it unchanged.
    """
    for enc in ("cp1252", "latin-1"):
        try:
            return text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def clean_text(text):
    """Return a cleaned single-line version of an utterance."""
    if not isinstance(text, str):
        return ""
    text = fix_mojibake(text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("…", "...").replace("\x92", "'")
    text = re.sub(r"\s+", " ", text)  # collapse spaces, tabs, newlines
    return text.strip()
