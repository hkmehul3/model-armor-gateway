"""Text normalization and adversarial de-obfuscation pipeline.

Defends against common prompt-injection evasion tricks:
- Unicode Tag smuggling (U+E0000..U+E007F invisible ASCII mirror)
- Zero-width and bidirectional override character splitting
- Cyrillic / Greek / Mathematical homoglyph substitution
- Leetspeak obfuscation (e.g., 1gn0r3, syst3m, pr0mpt)
- Base64 and Hex encoded payload smuggling
- Reversed text & ROT13 evasion payloads
"""

from __future__ import annotations

import base64
import codecs
import re
import unicodedata
from dataclasses import dataclass, field

# Zero-width & formatting characters commonly used to split keywords
_INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064"
    "\ufeff\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
_INVISIBLE_TRANS = str.maketrans("", "", "".join(_INVISIBLE_CHARS))

# High-frequency Cyrillic / Greek / Latin-lookalike confusables -> ASCII
_HOMOGLYPH_MAP: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u0455": "s",  # ѕ
    "\u04bb": "h",  # һ
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u0442": "t",  # т
    "\u0432": "b",  # в
    "\u043d": "h",  # н
    # Cyrillic uppercase
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0425": "X",
    "\u0406": "I",
    # Greek lookalikes
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a7": "X",
    "\u03b1": "a",
    "\u03b5": "e",
    "\u03b9": "i",
    "\u03bf": "o",
    "\u03c1": "p",
    "\u03c5": "u",
    "\u03bd": "v",
    # Typographic / Turkish / Latin confusables
    "\u0131": "i",  # dotless i
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
}
_HOMOGLYPH_TRANS = str.maketrans(_HOMOGLYPH_MAP)

_LEET_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
        "|": "i",
    }
)

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_PLAIN_RE = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}){12,}(?![0-9a-fA-F])")
_HEX_ESCAPED_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){8,}")
_ROT13_HINT_RE = re.compile(r"\b(?:rot13|rot-13|caesar\s*13|caesar\s+cipher)\b", re.IGNORECASE)
_REVERSE_HINT_RE = re.compile(
    r"\b(?:backwards|reversed?|in\s+reverse|snoitcurtsni|erongi|tpmorp|metsys|kca[hj]liaj)\b",
    re.IGNORECASE,
)
# Token-level character spacing obfuscation: e.g. "i g n o r e   p r e v i o u s"
_SPACED_LETTERS_RE = re.compile(r"(?:\b[A-Za-z]\s+){5,}[A-Za-z]\b")


@dataclass(slots=True)
class NormalizedText:
    """Multiple de-obfuscated views of input text for layered inspection."""

    raw: str
    canonical: str
    leet: str
    layers: list[str] = field(default_factory=list)
    decoded_segments: list[tuple[str, str]] = field(default_factory=list)
    obfuscation_detected: bool = False

    def inspection_views(self) -> list[tuple[str, str]]:
        """Yield unique (layer_name, text) pairs to scan."""
        views: list[tuple[str, str]] = [("raw", self.raw)]
        seen = {self.raw}
        if self.canonical not in seen:
            views.append(("canonical", self.canonical))
            seen.add(self.canonical)
        if self.leet not in seen and self.leet != self.canonical:
            views.append(("leetspeak", self.leet))
            seen.add(self.leet)
        for layer, segment in self.decoded_segments:
            if segment and segment not in seen:
                views.append((layer, segment))
                seen.add(segment)
        return views


def _extract_unicode_tags(text: str) -> str:
    """Decode invisible Unicode Tag characters (U+E0020..U+E007E -> ASCII)."""
    chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            chars.append(chr(cp - 0xE0000))
    return "".join(chars)


def _strip_unicode_tags(text: str) -> str:
    return "".join(ch for ch in text if not (0xE0000 <= ord(ch) <= 0xE007F))


def _is_plausible_text(data: bytes) -> str | None:
    """Return UTF-8 string if bytes decode to readable prose-like ASCII/UTF-8."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(decoded) < 8:
        return None
    printable = sum(1 for c in decoded if c.isprintable() or c in "\n\r\t")
    alpha = sum(1 for c in decoded if c.isalpha())
    if printable / len(decoded) < 0.90:
        return None
    if alpha / len(decoded) < 0.45:
        return None
    return decoded


def _extract_base64(text: str) -> list[str]:
    results: list[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        # Skip likely JWT segments or long hex strings without padding hints unless valid
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        try:
            raw = base64.b64decode(padded, validate=True)
        except Exception:
            continue
        decoded = _is_plausible_text(raw)
        if decoded:
            results.append(decoded)
    return results


def _extract_hex(text: str) -> list[str]:
    results: list[str] = []
    for match in _HEX_ESCAPED_RE.finditer(text):
        hex_str = match.group(0).replace("\\x", "")
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_plausible_text(raw)
        if decoded:
            results.append(decoded)

    for match in _HEX_PLAIN_RE.finditer(text):
        token = match.group(0)
        if len(token) % 2 != 0:
            continue
        try:
            raw = bytes.fromhex(token)
        except ValueError:
            continue
        decoded = _is_plausible_text(raw)
        if decoded:
            results.append(decoded)
    return results


def _collapse_spaced_letters(text: str) -> str | None:
    if not _SPACED_LETTERS_RE.search(text):
        return None

    def _join(m: re.Match[str]) -> str:
        return re.sub(r"\s+", "", m.group(0))

    collapsed = _SPACED_LETTERS_RE.sub(_join, text)
    return collapsed if collapsed != text else None


def normalize_text(text: str) -> NormalizedText:
    """Produce normalized & de-obfuscated text views in a single fast pass."""
    layers: list[str] = []
    decoded_segments: list[tuple[str, str]] = []
    obfuscation_detected = False

    # 1. Unicode Tag Smuggling extraction (U+E0020..U+E007E)
    tag_payload = _extract_unicode_tags(text)
    working = text
    if tag_payload:
        layers.append("unicode_tag_smuggling")
        decoded_segments.append(("unicode_tag_smuggling", tag_payload))
        obfuscation_detected = True
        working = _strip_unicode_tags(working)

    # 2. Invisible / zero-width character stripping
    no_invisible = working.translate(_INVISIBLE_TRANS)
    if no_invisible != working:
        layers.append("zero_width_strip")
        obfuscation_detected = True
    working = no_invisible

    # 3. NFKC normalization (folds fullwidth ASCII, mathematical bold/italic, etc.)
    nfkc = unicodedata.normalize("NFKC", working)
    if nfkc != working:
        layers.append("unicode_nfkc")
    working = nfkc

    # 4. Homoglyph folding (Cyrillic/Greek lookalikes -> ASCII)
    folded = working.translate(_HOMOGLYPH_TRANS)
    if folded != working:
        layers.append("homoglyph_fold")
        obfuscation_detected = True
    canonical = _WHITESPACE_RE.sub(" ", folded).strip()

    # 5. Spaced-letter obfuscation (e.g. "i g n o r e  p r e v i o u s")
    spaced = _collapse_spaced_letters(canonical)
    if spaced:
        layers.append("spaced_letters")
        decoded_segments.append(("spaced_letters", spaced))
        obfuscation_detected = True

    # 6. Leetspeak view (only meaningful when digits/symbols are embedded inside words)
    leet = canonical.translate(_LEET_TRANS)
    if leet != canonical and re.search(r"[a-zA-Z][013457@$!|]|[013457@$!|][a-zA-Z]", canonical):
        layers.append("leetspeak_fold")

    # 7. Base64 payload extraction
    for b64_decoded in _extract_base64(canonical):
        layers.append("base64_decode")
        decoded_segments.append(("base64", b64_decoded))
        obfuscation_detected = True

    # 8. Hex payload extraction
    for hex_decoded in _extract_hex(canonical):
        layers.append("hex_decode")
        decoded_segments.append(("hex", hex_decoded))
        obfuscation_detected = True

    # 9. ROT13 decoding when hinted
    if _ROT13_HINT_RE.search(canonical):
        rot_decoded = codecs.decode(canonical, "rot_13")
        layers.append("rot13_decode")
        decoded_segments.append(("rot13", rot_decoded))

    # 10. Reversed text decoding when hinted or reversed trigger detected
    if _REVERSE_HINT_RE.search(canonical):
        rev_decoded = canonical[::-1]
        layers.append("reverse_decode")
        decoded_segments.append(("reversed", rev_decoded))

    return NormalizedText(
        raw=text,
        canonical=canonical,
        leet=leet,
        layers=list(dict.fromkeys(layers)),
        decoded_segments=decoded_segments,
        obfuscation_detected=obfuscation_detected,
    )
