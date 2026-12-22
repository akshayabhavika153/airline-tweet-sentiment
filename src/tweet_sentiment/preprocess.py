"""Tweet normalisation, shared by training and inference."""

import html
import re

_URL = re.compile(r"https?://\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_ELONGATION = re.compile(r"(\w)\1{3,}")
_WHITESPACE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """Normalise a tweet to match the pre-training format of the base model.

    Mentions become ``@user`` and links become ``http``; emojis, punctuation
    and negations are kept because they carry sentiment.

    >>> clean_tweet("@united lost my bag   http://t.co/x #fail &amp; sooooo sad")
    '@user lost my bag http fail & sooo sad'
    """
    text = html.unescape(text)
    text = _URL.sub("http", text)
    text = _MENTION.sub("@user", text)
    text = _HASHTAG.sub(r"\1", text)
    text = _ELONGATION.sub(r"\1\1\1", text)
    return _WHITESPACE.sub(" ", text).strip()
