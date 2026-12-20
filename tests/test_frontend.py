import random
import types

import pytest
from conftest import VOCAB

from ema_lightning.frontend import BLOCK_BYTES, POLICY, Frontend, blocks, halve

ALPHABET = set(VOCAB[2:])


class Recorder:
    def __init__(self):
        self.calls = []

    def normalize(self, text, *, ambiguity_policy="preserve", **_):
        self.calls.append(ambiguity_policy)
        return types.SimpleNamespace(normalized_text=text)


def test_turkish_lowercasing_and_folding():
    f = Frontend(VOCAB)
    assert f.alphabet("İSTANBUL'da IŞIK") == "istanbul'da ışık"
    assert f.alphabet("Café “déjà vu” — tamam…") == 'cafe "deja vu" - tamam...'
    assert f.alphabet("Şöyle 🙂 güzel") == "şöyle güzel"


def test_asks_the_normalizer_for_the_fallback_policy():
    f = Frontend(VOCAB)
    f.normalizer = Recorder()
    f("5 kişi")
    assert POLICY == "fallback" and f.normalizer.calls == ["fallback"]


def test_never_raises_and_only_emits_the_alphabet():
    f = Frontend(VOCAB)
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(chr(rng.randrange(0, 0x2FFFF)) for _ in range(rng.randrange(0, 60)))
        out = f(text)
        assert isinstance(out, str) and set(out) <= ALPHABET


def test_normalizer_failure_keeps_the_text():
    class Broken:
        def normalize(self, *_, **__):
            raise RuntimeError("result limit")

    f = Frontend(VOCAB)
    f.normalizer = Broken()
    assert f("Merhaba dünya") == "merhaba dünya"


def test_long_text_is_normalized_in_safe_blocks():
    text = " ".join(["kelime"] * 5000)
    parts = list(blocks(text))
    assert len(parts) > 1 and all(len(p.encode()) <= BLOCK_BYTES for p in parts)
    assert " ".join(parts) == text


def test_many_short_records_are_retried_in_halves(caplog):
    class Limited:
        code = "limit_exceeded"

        def normalize(self, text, **_):
            if len(text.split()) > 300:
                error = RuntimeError("limit")
                error.code = "limit_exceeded"
                raise error
            return types.SimpleNamespace(normalized_text=text.replace("5", "beş"))

    f = Frontend(VOCAB)
    f.normalizer = Limited()
    with caplog.at_level("WARNING"):
        assert f(" ".join(["5"] * 2500)) == " ".join(["beş"] * 2500)
    assert not caplog.records
    assert len(list(blocks(" ".join(["x"] * 2500)))) == 1


def test_a_split_prefers_the_sentence_end_nearest_the_middle():
    words = ("bir iki üç dört. beş altı" + " yedi" * 4).split()
    assert halve(words) == 4
    assert halve(["a", "b", "c", "d"]) == 2
    assert halve(["10", "kg"]) == 1


def test_a_split_does_not_follow_an_abbreviation_or_ordinal():
    read = Frontend(VOCAB).read
    words = "bir iki üç Dr. Ahmet dört beş altı".split()
    assert halve(words) == 4  # on its own, "Dr." looks like a sentence end
    assert halve(words, read) != 4
    assert halve("bir iki üç 3. kat dört beş altı".split(), read) != 4
    assert halve("Ali geldi. Dr. Ahmet dört beş".split(), read) == 2
    assert halve("bir iki geldi. dört beş altı".split(), read) == 3


def test_fallback_to_raw_text_is_logged(caplog):
    class Broken:
        def normalize(self, *_, **__):
            raise RuntimeError("boom")

    f = Frontend(VOCAB)
    f.normalizer = Broken()
    with caplog.at_level("WARNING", logger="ema_lightning.frontend"):
        assert f("Merhaba") == "merhaba"
    assert "boom" in caplog.text


def test_real_normalizer_survives_many_short_records():
    out = Frontend(VOCAB)(" ".join(["5"] * 3800))
    assert not any(ch.isdigit() for ch in out) and len(out.split()) >= 3800


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("5 kişi geldi.", "beş kişi geldi."),
        ("Toplantı 14:30'da.", "toplantı on dört otuzda."),
        ("Bütçe 1.250.000 TL.", "bütçe bir milyon iki yüz elli bin türk lirası."),
        ("%15 indirim", "yüzde on beş indirim"),
        ("Kod: 00042", "kod: sıfır sıfır sıfır dört iki"),
        ("ChatGPT'ye sordum.", "çet ci pi tiye sordum."),
        ("Instagram'da gördüm, WhatsApp'tan yazdım.", "instagramda gördüm, vatsaptan yazdım."),
        ("TRT'de yayınlandı.", "te re tede yayınlandı."),
        ("SON DAKİKA", "son dakika"),
    ],
)
def test_reads_numbers_and_notation_aloud(text, spoken):
    assert Frontend(VOCAB)(text) == spoken


def test_fallback_leaves_no_digit_unread():
    out = Frontend(VOCAB)("Saat 25:70, 40.03.2026, IV. Murat, 10-15 kişi, 3. kat, x² ve 🫠")
    assert out and not any(ch.isdigit() for ch in out)
