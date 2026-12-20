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
UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


class Frontend:
    def __init__(self, vocab):
        self.vocab = frozenset(vocab)
        self.normalizer = Normalizer()

    def __call__(self, text):
        text = UNSAFE.sub(" ", text.encode("utf-8", "ignore").decode("utf-8"))
        if not text.strip():
            return ""
        return self.alphabet(" ".join(self.spoken(block) for block in blocks(text)))

    def read(self, text):
        return self.normalizer.normalize(text, ambiguity_policy=POLICY)

    def spoken(self, text):
        try:
            return self.read(text).normalized_text
        except Exception as error:  # invalid input or a resource limit: keep the words rather than lose the sentence
            words = text.split()
            if getattr(error, "code", None) == "limit_exceeded" and len(words) > 1:
                half = halve(words, self.read)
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


def halve(words, read=None):
    """Where to cut a word list in two: after the sentence end nearest the middle, else near the middle.

    A cut inside a phrase can change how it is read ("10 kg" read alone is "on kg", not "on kilogram").
    With `read`, the normalizer decides whether a period ends a sentence, so the list is never cut
    after "Dr." or the ordinal "3." ("3. kat" is "üçüncü kat", but "3." read alone is "üç.").
    """
    middle = len(words) // 2
    reach = max(1, len(words) // 4)
    near = [i for offset in range(reach + 1) for i in (middle - offset, middle + offset) if 0 < i < len(words)]
    for i in near:
        if words[i - 1].endswith(SENTENCE_END) and not joined(words[i - 1], words[i], read):
            return i
    for i in near:
        if not joined(words[i - 1], words[i], read):
            return i
    return middle


def joined(word, next_word, read):
    """Whether the normalizer reads the period at the end of `word` as part of it, as in "Dr." or "3."."""
    if read is None or not word.endswith("."):
        return False
    period = len(word.encode("utf-8")) - 1
    try:
        segments = read(f"{word} {next_word}").segments
    except Exception:  # text never raises; without an answer, treat the period as a sentence end
        return False
    return any(s.kind != "verbatim" and s.start_byte <= period < s.end_byte for s in segments)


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
