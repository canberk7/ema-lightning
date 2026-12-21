"""Text frontend: any written Turkish in, text in the model's own alphabet out.

normalizer-tr reads numbers, dates, times, money, units, symbols and abbreviations aloud. Its
"fallback" policy leaves nothing unread: notation it cannot resolve is spoken literally instead of
being kept as written. The alphabet step then lowercases the Turkish way and drops whatever the
model cannot read. Nothing here ever raises on text.
"""
import logging
import re
import unicodedata

from normalizer_tr import Normalizer

log = logging.getLogger(__name__)

POLICY = "fallback"
BLOCK_BYTES = 8 * 1024
SENTENCE_END = (".", "!", "?", ";")
TURKISH = frozenset("çğıöşüÇĞİÖŞÜ")
TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "´": "'", "`": "'", "“": '"', "”": '"', "„": '"',
                            "«": '"', "»": '"', "–": "-", "—": "-", "−": "-", "…": "..."})
# List the controls explicitly (no regex ranges), preserving tab and line feed.
UNSAFE = re.compile(
    "[\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0d\x0e\x0f"
    "\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f"
    "\x7f\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c\x8d\x8e\x8f"
    "\x90\x91\x92\x93\x94\x95\x96\x97\x98\x99\x9a\x9b\x9c\x9d\x9e\x9f"
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069]"
)


class Frontend:
    def __init__(self, vocab):
        self.vocab = frozenset(vocab)
        self.normalizer = Normalizer()

    def __call__(self, text):
        text = UNSAFE.sub(" ", text.encode("utf-8", "ignore").decode("utf-8"))
        if not text.strip():
            return ""
        return self.alphabet(" ".join(self.spoken(block) for block in blocks(text)))

    def spoken(self, text):
        try:
            return self.normalizer.normalize(text, ambiguity_policy=POLICY).normalized_text
        except Exception as error:  # invalid input or a resource limit: keep the words rather than lose the sentence
            words = text.split()
            if getattr(error, "code", None) == "limit_exceeded" and len(words) > 1:
                half = halve(words)
                return f"{self.spoken(' '.join(words[:half]))} {self.spoken(' '.join(words[half:]))}"
            log.warning("normalizer-tr failed on %d words, keeping the text as written: %r", len(words), error)
            return text

    def alphabet(self, text):
        text = text.translate(TYPOGRAPHY).replace("İ", "i").replace("I", "ı").lower()
        out = []
        for ch in text:
            if ch not in TURKISH:
                ch = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
            out.append(ch if ch and all(c in self.vocab for c in ch) else " ")
        return re.sub(r"\s+", " ", "".join(out)).strip()


def halve(words):
    """Where to cut a word list in two: after the sentence end nearest the middle, else at the middle.

    A cut inside a phrase can change how it is read ("10 kg" read alone is "on kg", not "on kilogram").
    """
    middle = len(words) // 2
    reach = max(1, len(words) // 4)
    for offset in range(reach + 1):
        for i in (middle - offset, middle + offset):
            if 0 < i < len(words) and words[i - 1].endswith(SENTENCE_END):
                return i
    return middle


def blocks(text):
    """Split at whitespace into pieces of at most BLOCK_BYTES; spoken() splits again when the normalizer refuses one."""
    words, block, size = text.split(), [], 0
    for word in words:
        n = len(word.encode("utf-8")) + 1
        if block and size + n > BLOCK_BYTES:
            yield " ".join(block)
            block, size = [], 0
        block.append(word)
        size += n
    if block:
        yield " ".join(block)
