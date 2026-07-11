from enum import Enum


class TokenType(Enum):
    """Structural categories used to validate token ordering."""

    META = 0
    ONSET = 1
    DURATION = 2
    STRING = 3


def token_type(token):
    """Classify a token as metadata, onset, duration, or string content."""
    if "onset" in token:
        return TokenType.ONSET
    elif "duration" in token:
        return TokenType.DURATION
    elif "string" in token or token == "rest":
        return TokenType.STRING
    else:
        return TokenType.META
