import hashlib
import unicodedata


def identity(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode()).digest()


def partition(digest):
    bucket = int.from_bytes(digest[:4], "big") % 1000
    if bucket < 20:
        return "val"
    return "B" if bucket < 220 else "A"
