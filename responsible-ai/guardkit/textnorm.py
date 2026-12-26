"""Text normalisation that remembers where each character came from.

Attackers hide digits and keywords with full-width characters, zero-width spaces and
look-alike letters. Detectors run on the normalised text; spans map back to the original.
"""
import unicodedata

_CONFUSABLE = str.maketrans("аеорсухіѕјԁһӏΑΒΕΗΙΚΜΝΟΡΤΧοАВЕКМНОРСТХ",
                            "aeopcyxisjdhlABEHIKMNOPTXoABEKMHOPCTX")
_DASHES = "‐‑‒–—−"


def normalise(text):
    """Return (normalised text, index map), where map[i] is the source offset of character i."""
    out, index = [], []
    for i, ch in enumerate(text):
        if unicodedata.category(ch) == "Cf":  # zero-width characters, bidi controls
            continue
        if ch in _DASHES:
            ch = "-"
        for c in unicodedata.normalize("NFKC", ch).translate(_CONFUSABLE):
            if c.isdigit() and not c.isascii():  # Devanagari and other digits
                c = str(unicodedata.digit(c, c))
            out.append(c)
            index.append(i)
    return "".join(out), index
