"""marker JSON -> Pandoc Markdown with semantic structure.

marker's own Markdown renderer flattens everything that makes scientific
layouts hard to read on an e-reader. This module works on marker's block tree
(JSON output) instead and emits Pandoc Markdown that keeps:

  * footnotes as real notes ([^id]) linked to their reference marks,
  * figures as one image (split figures merged) with their caption,
  * tables as real HTML tables (merged cells intact) instead of linearised text,
  * info boxes as ::: {.box} divs, moved out of the running text,
  * paragraphs that a page break, figure, box or footnote split in two, re-joined,
  * italic/bold recovered from the PDF fonts where marker lost it,
  * consistent heading levels, no publisher cover sheet, no running heads,
  * only links whose text matches their target (marker's link offsets drift),
  * sub/superscripts and drop caps that the PDF text layer or marker lost,
  * figure crops snapped to what the PDF really draws there (marker's layout
    boxes can be off by several lines), never including captions or body text.

Everything here is pure Python; `analyzer` (pdfanalysis.PdfAnalyzer) is optional.
"""
import base64
import contextvars
import difflib
import html as htmllib
import os
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from urllib.parse import quote

TABLE_IMAGE_MIN_COLS = int(os.environ.get("TABLE_IMAGE_MIN_COLS", "7"))
# From this many columns a table is set in smaller type to fit a phone-sized screen.
TABLE_WIDE_COLS = int(os.environ.get("TABLE_WIDE_COLS", "5"))
FIGURE_DPI = int(os.environ.get("FIGURE_DPI", "220"))
FIGURE_MAX_PX = int(os.environ.get("FIGURE_MAX_PX", "1600"))
# Tables shown as pictures are mostly small type: sharper than figures, so the
# reader's image zoom stays legible.
TABLE_IMAGE_DPI = int(os.environ.get("TABLE_IMAGE_DPI", "300"))
TABLE_IMAGE_MAX_PX = int(os.environ.get("TABLE_IMAGE_MAX_PX", "2400"))
# Uncaptioned pictures smaller than this (fraction of the page) are publisher
# logos, licence badges, "Check for updates" buttons and the like.
DECORATION_MAX_AREA = float(os.environ.get("DECORATION_MAX_AREA", "0.025"))
# Tallest image (height / width) shown at full width: 0.85 of a 3:4 screen.
PORTRAIT_FIT = 0.85 * 4 / 3

PARA_TYPES = {"Text", "TextInlineMath", "Handwriting", "ComplexRegion", "ListItem"}
IMAGE_TYPES = {"Figure", "Picture"}
DROP_TYPES = {"PageHeader", "PageFooter", "TableOfContents", "Reference", "Line", "Span"}
REFERENCE_HEADINGS = re.compile(
    r"^\W*(references|bibliography|literature( cited)?|works cited|sources|literatur(verzeichnis)?|"
    r"quellen(verzeichnis)?|références|bibliografía)\W*$", re.I)
FOOTNOTE_SYMBOLS = "*∗†‡§¶‖"
# Publisher download stamps printed up the side of each page (Wiley, Taylor & Francis, JSTOR...).
# OCR reads them a little differently on every page, so they don't count as repeated text.
DOWNLOAD_STAMP = re.compile(
    r"downloaded from|this content downloaded|terms and conditions|terms of use|"
    r"creative commons licen[cs]e|for personal use only|online library", re.I)
BULLETS = {"•", "●", "▪", "◦", "‣", "∙", "·"}
ELLIPSES = {"...", "…", "–", "-"}
CAPTION_LABEL = re.compile(r"^\W*(fig(ure)?|tab(le)?|abb(ildung)?|tabelle|plate|chart|scheme)\.?\s*[\dIVXS]", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
AFFILIATION = re.compile(r"\b(universit|institut|department|laborator|centre|center|school of|faculty|"
                         r"college|corresponding author|e-?mail|present address)", re.I)
CONTINUATION_WORDS = {
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "by", "for", "with", "from", "as",
    "at", "that", "which", "is", "are", "was", "were", "be", "this", "these", "its", "their",
    "der", "die", "das", "und", "oder", "von", "zu", "mit", "für", "ein", "eine", "des", "dem", "den",
}


# --------------------------------------------------------------------------- HTML tree

class _Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag, attrs=None):
        self.tag, self.attrs, self.children = tag, dict(attrs or {}), []


VOID_TAGS = {"br", "img", "hr", "col", "wbr", "input", "meta", "link"}


class _TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = _Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(_Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


_ESCAPED_TAG = re.compile(r"&(?:amp;)*lt;(/?)(sub|sup|i|b|em|strong|u)\s*&(?:amp;)*gt;", re.I)
# marker flags the first glyph of the escaped tag as a script: "<sup>&amp;</sup>lt;sup&amp;gt;1"
_SPLIT_ESCAPE = re.compile(r"<(sup|sub)\b[^>]*>\s*(&(?:amp;)*)\s*</\1\s*>((?:amp;)*lt;)", re.I)


def _close_scripts(html):
    """Close a restored <sup>/<sub> whose escaped closing tag OCR lost after its
    first word, instead of letting it swallow the rest of the block."""
    parts = re.split(r"(</?(?:sup|sub)\b[^>]*>)", html)
    for i, part in enumerate(parts):
        m = re.fullmatch(r"<(sup|sub)\b[^>]*>", part, re.I)
        if not m:
            continue
        tag = m.group(1).lower()
        nxt = next((p for p in parts[i + 1:] if re.fullmatch(rf"</?{tag}\b[^>]*>", p, re.I)), "")
        if nxt.lower().startswith(f"</{tag}") or i + 1 >= len(parts):
            continue
        parts[i + 1] = re.sub(r"^(\s*[^\s<]{1,8})", rf"\1</{tag}>", parts[i + 1], count=1)
    return "".join(parts)


_INTERNAL_LINK = re.compile(r"<a\b[^>]*\bhref=[\"']#[^>]*>(.*?)</a>", re.S | re.I)
_TEX_TEXT = re.compile(r"(<[^>]+>)|\$(?=\S)([^$<>]{1,200}?[\\^_{}][^$<>]{0,200}?)(?<=\S)\$")
_CITATION = r"(?:<sup>[\d,;\-–\s*†‡§]+</sup>|<math display=\"inline\">\s*\^\s*\{?[\d,;\-–\s]+\}?\s*</math>)"
_LINK = re.compile(r"<a\b[^>]*\bhref=\"([^\"]+)\"[^>]*>([^<]*)</a>", re.I)


def _url_key(s):
    s = re.sub(r"[^\w.:/~%?=&#+\-]", "", htmllib.unescape(s).lower())    # "(www.x.net)" -> "www.x.net"
    return re.sub(r"^(https?://|doi:)", "", s)


def _mend_links(html):
    """An address broken at a line end comes as two links ("https://grace.jpl.nasa." +
    "gov/") or as a link and plain text, as marker's link spans drift: one link."""
    out, pos = [], 0
    for m in _LINK.finditer(html):
        if m.start() < pos:
            continue
        href, text = m.group(1), m.group(2)
        end = m.end()
        while True:
            # the next link to the same address, or plain text that continues it
            nxt = _LINK.match(html, end + len(re.match(r"\s*", html[end:]).group(0)))
            joined = nxt and _url_key(text + nxt.group(2)).rstrip(".,;)")
            if nxt and nxt.group(1) == href and len(_url_key(text)) >= 4 and joined in _url_key(href):
                text, end = text.strip() + nxt.group(2), nxt.end()
                continue
            tail = re.match(r"\s*([^\s<]{2,})", html[end:])
            if (tail and len(_url_key(text)) >= 4
                    and _url_key(href).startswith(_url_key(text + tail.group(1)).rstrip(".,;)"))):
                text, end = text.strip() + tail.group(1), end + tail.end()
                continue
            break
        space = " " if text != text.rstrip() else ""        # "gov/ (JPL)": keep the gap
        out.append(html[pos:m.start()] + html[m.start():m.start(2)] + text.rstrip() + "</a>" + space)
        pos = end
    return "".join(out) + html[pos:]


def _normalize_markup(html):
    # Internal links (marker's citation and cross-reference anchors) are never shown,
    # and their spans drift: "validat<a href="#page-11-3">e70</a>" would split words.
    html = _INTERNAL_LINK.sub(r"\1", html)
    # TeX left as text ("studies $^{36,37,41-44}$"): math, like marker's other formulas.
    # Only with TeX syntax inside, so prices ("$5 and $10") stay text.
    html = _TEX_TEXT.sub(lambda m: m.group(1) or f'<math display="inline">{m.group(2)}</math>', html)
    # Citations sit flush against the word they cite ("years ^106,107^" read with a
    # space); labels ("USA. ²Jet Propulsion", "USA. ³ Department") keep theirs.
    html = re.sub(r"(?<=[\w,;:)\]])\s+(" + _CITATION + r")(?=[\s.,;:)<]|$)", r"\1", html)
    html = re.sub(r"(" + _CITATION + r")\s+(?=[.,;:](?:\s|$|<))", r"\1", html)
    return _mend_links(html) if "<a" in html else html


def restore_tags(html):
    """marker sometimes HTML-escapes the formatting tags of OCR'd lines, once or
    twice, so "CO<sub>2</sub>" arrives as the literal text "CO&lt;sub&gt;2&lt;/sub&gt;"
    (or "&amp;lt;sub&amp;gt;"). Nested duplicates this leaves are flattened when rendering."""
    if not html:
        return html
    html = _SPLIT_ESCAPE.sub(r"\2\3", html)
    html, n = _ESCAPED_TAG.subn(lambda m: f"<{m.group(1)}{m.group(2).lower()}>", html)
    # "<sup>&lt;sup&gt;1</sup>" -> "<sup><sup>1</sup>": one tag opened twice, closed once
    html = re.sub(r"<(sup|sub|i|b|em|strong|u)>(\s*<\1>)+", r"<\1>", html)
    return _normalize_markup(_close_scripts(html) if n else html)


def parse_html(s):
    tb = _TreeBuilder()
    tb.feed(s or "")
    tb.close()
    return tb.root


def plain_text(node):
    if isinstance(node, str):
        return node
    if node.tag in ("content-ref", "img"):
        return ""
    return "".join(plain_text(c) for c in node.children)


def html_plain(s):
    return re.sub(r"\s+", " ", plain_text(parse_html(s))).strip()


# --------------------------------------------------------------------------- text fixes

_SPACING_ACCENTS = {"¨": "\u0308", "´": "\u0301", "ˆ": "\u0302", "˜": "\u0303", "¸": "\u0327",
                    "˚": "\u030a", "ˇ": "\u030c", "˘": "\u0306", "˙": "\u0307", "˝": "\u030b"}
_ACCENT_CLASS = "".join(_SPACING_ACCENTS)
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "\u00ad": "",
              "\ufffe": ""}  # U+FFFE: pdfium's marker for a soft hyphen at a line break


def _compose(base, accent):
    if accent == "´" and base.lower() not in "aeiouy":
        return None  # "don´t" is an apostrophe, not ń
    composed = unicodedata.normalize("NFC", base + _SPACING_ACCENTS[accent])
    return composed if len(composed) == 1 else None


# Some publisher fonts (MathPi-style symbol fonts) map math glyphs to Latin-1 code
# points: "WS ¼ WFloc", "ð1Þ", "WAloc þ". Only repaired when a document shows the pattern.
_MATHPI = contextvars.ContextVar("mathpi", default=False)
_MATHPI_PAIR = re.compile(r"ð([^ðÞ\n]{0,40})Þ")
_MATHPI_MAP = {"¼": "=", "þ": "+"}


def fix_text(s):
    """Repair text-layer artefacts common in TeX-made and older PDFs."""
    if not s:
        return s
    for k, v in _LIGATURES.items():
        s = s.replace(k, v)
    if _MATHPI.get():
        s = _MATHPI_PAIR.sub(r"(\1)", s)
        for k, v in _MATHPI_MAP.items():
            s = s.replace(k, v)
    # "Hovmo¨ller", "c¸a" -> "Hovmöller", "ça" (spacing accent after the letter)
    s = re.sub(rf"([A-Za-z])([{_ACCENT_CLASS}])",
               lambda m: _compose(m.group(1), m.group(2)) or m.group(0), s)
    # "¨uber" -> "über" (accent before the letter, at a word start)
    s = re.sub(rf"(?<![A-Za-z])([{_ACCENT_CLASS}])([A-Za-z])",
               lambda m: _compose(m.group(2), m.group(1)) or m.group(0), s)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e\x0f\x12-\x1f]", "", s)


_MD_ESCAPE = re.compile(r"([\\`*_{}\[\]<>$^~#|@&])")
NOTE_TOKEN = re.compile(r"\x10([^\x11]+)\x11")


def md_escape(s):
    return _MD_ESCAPE.sub(r"\\\1", s)


def escape_line_start(md):
    """Stop a paragraph's first characters from being read as list/div/etc. syntax."""
    m = re.match(r"(\d+|[A-Za-z]|[ivxlcdmIVXLCDM]+)([.)])(\s|$)", md)
    if m:
        return md[:m.end(1)] + "\\" + md[m.end(1):]
    if re.match(r"\(\s*(\d+|[A-Za-z]|[ivxlcdm]+)\s*\)(\s|$)", md):
        return "\\" + md
    if md[:1] in "-+:%=":
        return "\\" + md
    return md


# --------------------------------------------------------------------------- lists

# A list item's own number: "1." "1)" "(1)" "a." "(iv)", or a bare "1" (some journals).
_ENUM = re.compile(r"(?:\((?P<paren>\d{1,3}|[a-z]|[ivx]{1,6})\)|(?P<tok>\d{1,3}|[a-z]|[ivx]{1,6})(?P<delim>[.)])"
                   r"|(?P<bare>\d{1,3}))(?=\s)")
_ROMAN = {"i": 1, "v": 5, "x": 10}


def _roman(tok):
    vals = [_ROMAN[c] for c in tok]
    return sum(-v if i + 1 < len(vals) and v < vals[i + 1] else v for i, v in enumerate(vals))


def _enumerator(text):
    """-> (kind, delim, token) of the number a list item starts with, or None.
    kind: "decimal", "alpha" or "roman" ("i" stays ambiguous: kind "alpha|roman")."""
    m = _ENUM.match(text.lstrip())
    if not m:
        return None
    if m.group("paren"):
        tok, delim = m.group("paren"), "()"
    elif m.group("bare"):
        tok, delim = m.group("bare"), "."
    else:
        tok, delim = m.group("tok"), m.group("delim")
    if tok.isdigit():
        return "decimal", delim, tok
    if re.fullmatch(r"[ivx]+", tok):
        return ("alpha|roman" if len(tok) == 1 else "roman"), delim, tok
    return "alpha", delim, tok


def _enum_value(kind, tok):
    return int(tok) if kind == "decimal" else _roman(tok) if kind == "roman" else ord(tok) - 96


def _numbering(texts):
    """-> (kind, delim, [values]) if every text starts with the next number of one
    sequence (1, 2, 3 / a, b, c / i, ii, iii, in one delimiter style), else None."""
    enums = [_enumerator(t) for t in texts]
    if not enums or None in enums or len({d for _, d, _ in enums}) != 1:
        return None
    for kind in ("decimal", "alpha", "roman"):
        if not all(kind in k.split("|") for k, _, _ in enums):
            continue
        values = [_enum_value(kind, tok) for _, _, tok in enums]
        if all(b == a + 1 for a, b in zip(values, values[1:])):
            return kind, enums[0][1], values
    return None


def _run_in(text):
    """True for '1. The chief executive ... 2. The legislature ...': numbered points
    set as one running paragraph (a quotation), which is not a list."""
    e = _enumerator(text)
    if not e or e[0] != "decimal":
        return False
    nxt = int(e[2]) + 1
    marker = {"()": rf"\({nxt}\)", ".": rf"{nxt}\.", ")": rf"{nxt}\)"}[e[1]]
    return re.search(rf"[.;:?!'’\"”)]\s+{marker}\s+\S", text) is not None


def _list_marker(kind, delim, value):
    tok = str(value) if kind == "decimal" else chr(96 + value) if kind == "alpha" else \
        "".join(r * n for r, n in _roman_digits(value))
    return f"({tok})" if delim == "()" else tok + delim


def _roman_digits(value):
    out = []
    for r, v in (("x", 10), ("ix", 9), ("v", 5), ("iv", 4), ("i", 1)):
        n, value = divmod(value, v)
        out.append((r, n))
    return out


def _split_html(html, k):
    """Split an inline html fragment before its k-th non-space text character;
    tags open at that point are closed in the head and reopened in the tail."""
    count, stack, pos = 0, [], 0
    for m in re.finditer(r"<(/?)([a-zA-Z][\w-]*)[^>]*?(/?)>|&#?\w+;|[^<&]", html):
        if m.group(2):
            if m.group(1):
                if stack and stack[-1][0] == m.group(2).lower():
                    stack.pop()
            elif not m.group(3) and m.group(2).lower() not in ("br", "img", "hr"):
                stack.append((m.group(2).lower(), m.group(0)))
            continue
        if not m.group(0).isspace():
            if count == k:
                pos = m.start()
                break
            count += 1
    else:
        return html, ""
    head = html[:pos].rstrip() + "".join(f"</{name}>" for name, _ in reversed(stack))
    tail = "".join(tag for _, tag in stack) + html[pos:]
    return head, tail


# --------------------------------------------------------------------------- math

_TEXTY_MATH = re.compile(r"[\^_=]|\\(frac|sum|int|sqrt|left|begin|partial|alpha|beta|gamma|delta|"
                         r"lambda|mu|sigma|pi|theta|cdot|times|leq|geq|approx|infty)")


def _looks_like_text(tex):
    bare = re.sub(r"\\[A-Za-z]+", " ", tex)
    words = re.findall(r"\b[A-Za-z]{4,}\b", bare)
    return len(words) >= 5 and not _TEXTY_MATH.search(tex)


def _plainify_tex(tex):
    s = re.sub(r"\\(text|mathrm|textrm|textit|mathit|mbox|operatorname)\s*\{([^{}]*)\}", r"\2", tex)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"\\([%$&#_{}])", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+", "", s)
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def clean_tex(tex):
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex or "")
    return re.sub(r"\s+", " ", tex).strip()


_GREEK = {name: chr(code) for name, code in (
    ("alpha", 0x3B1), ("beta", 0x3B2), ("gamma", 0x3B3), ("delta", 0x3B4), ("epsilon", 0x3B5),
    ("varepsilon", 0x3B5), ("zeta", 0x3B6), ("eta", 0x3B7), ("theta", 0x3B8), ("vartheta", 0x3D1),
    ("iota", 0x3B9), ("kappa", 0x3BA), ("lambda", 0x3BB), ("mu", 0x3BC), ("nu", 0x3BD), ("xi", 0x3BE),
    ("pi", 0x3C0), ("rho", 0x3C1), ("sigma", 0x3C3), ("tau", 0x3C4), ("upsilon", 0x3C5), ("phi", 0x3C6),
    ("varphi", 0x3C6), ("chi", 0x3C7), ("psi", 0x3C8), ("omega", 0x3C9), ("Gamma", 0x393),
    ("Delta", 0x394), ("Theta", 0x398), ("Lambda", 0x39B), ("Xi", 0x39E), ("Pi", 0x3A0),
    ("Sigma", 0x3A3), ("Phi", 0x3A6), ("Psi", 0x3A8), ("Omega", 0x3A9))}
_SIMPLE_SYMBOLS = {**_GREEK, "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "sim": "~", "approx": "≈",
                   "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "circ": "°", "degree": "°",
                   "prime": "′", "permil": "‰", "infty": "∞", "rightarrow": "→", "to": "→",
                   "leftarrow": "←", "uparrow": "↑", "downarrow": "↓", "%": "%", ",": " ", ";": " ",
                   ":": " ", "!": "", " ": " ", "{": "{", "}": "}"}
_SIMPLE_TEXT_CMD = re.compile(r"\\(?:mathrm|text|textrm|mathit|textit|mathbf|textbf|mbox|rm)\s*\{([^{}\\^_]*)\}")
_SIMPLE_SCRIPT = re.compile(r"([\^_])(?:\{([^{}\^_]*)\}|([^{}\s\^_]))")


def simple_math(tex):
    """Short inline TeX that is really just text with sub/superscripts (CO_2,
    \\delta^{18}O_{atm}, 25^{\\circ}C, km^2) -> [(kind, text)], kind '', 'sup' or 'sub'.
    None for anything that needs real math layout. Rendering these as text keeps
    them in the reader's font and size instead of a fixed-size SVG."""
    if not tex or not re.search(r"[\^_]", tex):
        return None
    # "K_H = \text{HENRY-constant in mol/(m}^3 \times \text{Pa)}": a line of text, not math
    wordy = len(re.findall(r"[A-Za-z]{3,}", " ".join(_SIMPLE_TEXT_CMD.findall(tex)))) >= 2
    if len(tex) > (160 if wordy else 60):
        return None
    s = _SIMPLE_TEXT_CMD.sub(lambda m: m.group(1).replace(" ", "\x01"), tex)
    unknown = False

    def symbol(m):
        nonlocal unknown
        name = m.group(1)
        if name not in _SIMPLE_SYMBOLS:
            unknown = True
            return ""
        return _SIMPLE_SYMBOLS[name]
    s = re.sub(r"\\([A-Za-z]+|[%,;:! {}])\s*", symbol, s)
    if unknown:
        return None
    s = re.sub(r"\^\{?\s*°\s*\}?", "°", s)              # 25^{\circ}C -> 25°C
    s = re.sub(r"\^\{?\s*′\s*\}?", "′", s)
    parts, pos = [], 0
    for m in _SIMPLE_SCRIPT.finditer(s):
        parts.append(("", s[pos:m.start()]))
        parts.append(("sup" if m.group(1) == "^" else "sub", m.group(2) if m.group(2) is not None else m.group(3)))
        pos = m.end()
    parts.append(("", s[pos:]))
    out = []
    for kind, text in parts:
        if re.search(r"[{}\\^_]", text):
            return None                                  # nested scripts or leftovers
        text = re.sub(r"\s+", "", text).replace("\x01", " ")   # spaces in math mode are not text
        if text:
            out.append((kind, text))
    if not out or not all(re.fullmatch(r"[\w\s+\-−–=()\[\],.:;/'′°±∓×·~≈≤≥≠‰∞→←↑↓*|<>%]+", t) for _, t in out):
        return None
    return out


def math_md(tex, display):
    tex = clean_tex(tex)
    if not tex:
        return ""
    if _looks_like_text(tex):
        return md_escape(fix_text(_plainify_tex(tex)))
    simple = None if display else simple_math(tex)
    if simple:
        out = []
        for kind, text in simple:
            text = md_escape(text)
            if kind:
                delim = "^" if kind == "sup" else "~"
                text = delim + text.replace(" ", "\\ ") + delim
            out.append(text)
        return "".join(out)
    tex = tex.replace("$", r"\$")
    return f"$${tex}$$" if display else f"${tex}$"


# TeX as the PDF text layer spells it, to check marker's formula OCR against it.
_TEX_TRANSPARENT = {"text", "mathrm", "textrm", "mathit", "textit", "mathbf", "textbf", "mbox", "rm",
                    "operatorname", "mathsf", "boldsymbol", "overline", "underline", "bar", "hat", "vec",
                    "tilde", "dot", "left", "right", "big", "Big", "displaystyle", "limits"}
_TEX_WORDS = {"log", "ln", "exp", "lg", "sin", "cos", "tan", "lim", "max", "min", "det"}
_TEX_SYMBOLS = {**_SIMPLE_SYMBOLS, "subseteq": "⊆", "supseteq": "⊇", "subset": "⊂", "rightleftharpoons": "⇌",
                "leftrightarrow": "↔", "rightleftarrows": "⇄", "Rightarrow": "⇒", "Leftrightarrow": "⇔",
                "bullet": "•", "ldots": "...", "dots": "...", "cdots": "...", "sqrt": "√", "partial": "∂",
                "nabla": "∇", "sum": "∑", "int": "∫", "prod": "∏", "propto": "∝", "equiv": "≡",
                "ll": "≪", "gg": "≫", "in": "∈", "ast": "*", "star": "*", "mid": "|", "vert": "|",
                "langle": "⟨", "rangle": "⟩", "quad": " ", "qquad": " ", "frac": "", "{": "{", "}": "}"}
# Text-layer symbol -> TeX command, for symbols the formula OCR misread ("•" for "°").
_SYMBOL_TEX = {"°": "circ", "±": "pm", "×": "times", "·": "cdot", "≈": "approx", "≤": "leq", "≥": "geq",
               "≠": "neq", "→": "rightarrow", "←": "leftarrow", "∞": "infty", "‰": "permil", "μ": "mu",
               "Δ": "Delta", "∆": "Delta", "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "λ": "lambda",
               "σ": "sigma", "θ": "theta", "ρ": "rho", "η": "eta", "χ": "chi", "κ": "kappa", "ε": "epsilon"}
_MFOLD = {"∆": "Δ", "–": "-", "—": "-", "−": "-", "‐": "-", "µ": "μ", "’": "'", "′": "'", "∙": "·", "⋅": "·"}


def _mfold(ch):
    if _SYMBOL_JUNK.match(ch):
        return ch                                  # NFKC would make "¼" a "1"
    ch = _MFOLD.get(ch, ch)
    return (unicodedata.normalize("NFKC", ch) or ch)[0]


def _tex_chars(tex):
    """TeX -> [(char, position in tex or None)]: what the formula looks like as
    plain text (scripts flattened, commands as symbols, spacing dropped). Literal
    characters carry their position, a one-symbol command its (start, end) span:
    those can be edited in place."""
    out, i, n = [], 0, len(tex)
    while i < n:
        c = tex[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\s*|\\(.)", tex[i:], re.S)
            name = m.group(1) or m.group(2)
            start, i = i, i + m.end()
            if name == "tag":                      # \tag{Eq. 3} is printed "(Eq. 3)"
                depth, j = 0, i
                while j < n:
                    depth += {"{": 1, "}": -1}.get(tex[j], 0)
                    if depth == 0:
                        break
                    j += 1
                out.append(("(", None))
                out.extend((ch, i + 1 + k) for k, ch in enumerate(tex[i + 1:j]) if not ch.isspace())
                out.append((")", None))
                i = j + 1
            elif name in _TEX_TRANSPARENT:
                pass
            elif name in _TEX_WORDS:
                out.extend((ch, None) for ch in name)
            elif name in _TEX_SYMBOLS and len(_TEX_SYMBOLS[name]) == 1 and _TEX_SYMBOLS[name] not in " {}":
                out.append((_TEX_SYMBOLS[name], (start, i)))
            elif name in _TEX_SYMBOLS:
                out.extend((ch, None) for ch in _TEX_SYMBOLS[name] if not ch.isspace() and ch not in "{}")
            else:
                out.append(("\x00", None))         # unknown: never matches the text layer
            continue
        if c == "&":
            m = re.match(r"&#?\w+;", tex[i:])
            if m:
                out.extend((ch, None) for ch in htmllib.unescape(m.group(0)))
                i += m.end()
                continue
        if not (c.isspace() or c in "{}_^~"):
            out.append((c, i))
        i += 1
    return out


class _TextLayer:
    """A page's (or region's) text without whitespace, indexed once for aligning
    many formulas against it."""
    CONTEXT = 30                                   # projected characters around a formula

    def __init__(self, text):
        self.text = text
        self.folded = "".join(_mfold(c) for c in text)
        self._sm = difflib.SequenceMatcher(None, autojunk=False)
        self._sm.set_seq2(self.folded)
        self.proj = ""

    def align(self, chars, spans):
        """Per formula: (offset, opcodes) of its stretch of the projection `chars`,
        with context, against the text layer. Opcode i-indices are relative to the
        stretch (self.proj), j-indices absolute. Formulas not found are skipped."""
        whole = "".join(_mfold(c) for c, _ in chars)
        for st, en in spans:
            lo, hi = max(0, st - self.CONTEXT), min(len(whole), en + self.CONTEXT)
            piece = whole[lo:hi]
            if en - st < 1 or len(piece) < 4:
                continue
            self._sm.set_seq1(piece)
            anchor = self._sm.find_longest_match(0, len(piece), 0, len(self.folded))
            if anchor.size < min(12, 0.5 * len(piece)):
                continue                           # not found on the page: leave it alone
            j0 = max(0, anchor.b - anchor.a - 10)
            j1 = min(len(self.folded), anchor.b + len(piece) - anchor.a + 10)
            ops = difflib.SequenceMatcher(None, piece, self.folded[j0:j1], autojunk=False).get_opcodes()
            self.proj = piece
            yield lo, [(op, i1, i2, j0 + k1, j0 + k2) for op, i1, i2, k1, k2 in ops]


# Glyphs of symbol fonts without a proper Unicode mapping (MathPi's "¼" for "=").
_SYMBOL_JUNK = re.compile(r"[\x80-\xaf\xb8-\xbf\xd0\xde\xf0\xfe\ue000-\uf8ff\ufffd]")


_MATH_ELEM = re.compile(r"(<math\b[^>]*>)(.*?)(</math>)", re.S)


def _projection(html):
    """An html block as plain text against the text layer: [(char, (math#, tex pos) or None)]
    without whitespace, plus each formula's (start, end) in that list."""
    chars, spans, pos = [], [], 0
    for k, m in enumerate(_MATH_ELEM.finditer(html)):
        chars.extend((c, None) for c in htmllib.unescape(re.sub(r"<[^>]+>", "", html[pos:m.start()]))
                     if not c.isspace())
        start = len(chars)
        chars.extend((c, None if p is None else (k, p)) for c, p in _tex_chars(m.group(2)))
        spans.append((start, len(chars)))
        pos = m.end()
    chars.extend((c, None) for c in htmllib.unescape(re.sub(r"<[^>]+>", "", html[pos:])) if not c.isspace())
    return chars, spans


# --------------------------------------------------------------------------- links

_TRACKING_PARAM = re.compile(r"^(utm_\w+|enrichid|enrichsource|el|fbclid|gclid|mc_[ce]id|_hs\w+)$", re.I)


def clean_href(href):
    """Drop tracking parameters (utm_*, ResearchGate's enrichId/enrichSource...)."""
    if "?" not in href:
        return href
    base, _, rest = href.partition("?")
    query, hash_, frag = rest.partition("#")
    kept = [kv for kv in query.split("&") if kv and not _TRACKING_PARAM.match(kv.split("=", 1)[0])]
    return base + ("?" + "&".join(kept) if kept else "") + (hash_ + frag)


def keep_link(href, text):
    """marker's link spans drift on many PDFs, and repositories add links on
    reference titles: keep a link only if its visible text is (part of) the
    address itself, a URL, DOI or e-mail, not a run of words that happens to
    share a few letters with it."""
    if not href or href.startswith("#"):
        return False
    if len(text.split()) > 2:
        return False                  # words, not an address (a URL broken at a line end is 2 parts)
    h = href.lower()
    t = re.sub(r"\s+", "", text.lower()).strip(".,;:()[]")
    if h.startswith("mailto:"):
        return "@" in t
    if len(t) < 4:
        return False
    t = re.sub(r"^(https?://|doi:)", "", t)
    return t in h or (len(t) >= 8 and t[:8] in h)


def _unescape_md(s):
    return re.sub(r"\\(.)", r"\1", s)


_MD_LINK = re.compile(r"\[(?:\\.|[^\]\\])*\]\((?:\\.|[^)\\])*\)")


def _outside_links(md, fn):
    out, pos = [], 0
    for m in _MD_LINK.finditer(md):
        out.append(fn(md[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(fn(md[pos:]))
    return "".join(out)


def _link_dois(md):
    out, pos = [], 0
    while True:
        i = md.find("(doi:", pos)
        if i < 0:
            out.append(md[pos:])
            return "".join(out)
        j, depth = i + 1, 1
        while j < len(md) and depth:
            depth += {"(": 1, ")": -1}.get(md[j], 0)
            j += 1
        inner = md[i + 5:j - 1] if depth == 0 else ""
        doi_md = re.sub(r"\s+", "", inner)
        doi = _unescape_md(doi_md)
        if depth == 0 and re.match(r"10\.\d{4,9}/\S+", doi):
            out.append(md[pos:i] + f"(doi:[{doi_md}](https://doi.org/{quote(doi, safe='/:;()')}))")
        else:
            out.append(md[pos:j])
        pos = j


def _link_urls(md):
    def repl(m):
        url_md = m.group(0).rstrip(".,;:")
        tail = m.group(0)[len(url_md):]
        return f"[{url_md}]({quote(_unescape_md(url_md), safe=':/?#=&%~+@!$;,')}){tail}"
    return re.sub(r"(?<![\w(\[<])https?://(?:\\.|[^\s<>\\\])])+", repl, md)


def autolink(md):
    return _outside_links(_link_dois(md) if "(doi:" in md else md, _link_urls)


# --------------------------------------------------------------------------- inline rendering

@dataclass
class _Ctx:
    style_re: object = None
    styles: dict = None
    styled: bool = False
    heading: bool = False
    stats: dict = None
    script: str = ""          # inside <sup>/<sub>
    no_italic: bool = False   # the whole block is italic (rendered as one span)
    no_bold: bool = False     # the whole block is bold: that is its normal style


def _wrap(delim, inner):
    core = inner.strip()
    # Punctuation alone is not emphasis: publishers set citation commas in the bold
    # font ("Das<b>, </b>2002"), invisible on paper, and "Das**,** 2002" next to other
    # delimiters makes pandoc open a bold run that swallows the rest of the paragraph.
    if not core or not re.search(r"\w", _unescape_md(core)):
        return inner
    # "<b>, Anisha Aryal:</b>": the comma belongs to the sentence, not the name
    m = re.match(r"(?:[,;]\s*)+", core)
    if m:
        return inner[:len(inner) - len(inner.lstrip())] + m.group(0) + _wrap(delim, core[m.end():] + inner[len(inner.rstrip()):])
    lead = inner[:len(inner) - len(inner.lstrip())]
    trail = inner[len(inner.rstrip()):]
    return f"{lead}{delim}{core}{delim}{trail}"


def _text_md(text, ctx):
    text = re.sub(r"\s+", " ", fix_text(text))
    out = []
    pieces = re.split(r"(\x10[^\x11]+\x11)", text)
    for piece in pieces:
        m = NOTE_TOKEN.fullmatch(piece)
        if m:
            out.append(f"[^{m.group(1)}]")
        elif ctx.style_re is not None and not ctx.styled and not ctx.heading:
            pos = 0
            for sm in ctx.style_re.finditer(piece):
                style = ctx.styles.get(re.sub(r"\s+", " ", sm.group(0)))
                out.append(md_escape(piece[pos:sm.start()]))
                delim = "*" if style == "italic" else "**"
                if (style == "italic" and ctx.no_italic) or (style != "italic" and ctx.no_bold):
                    delim = ""
                out.append(f"{delim}{md_escape(sm.group(0))}{delim}")
                if ctx.stats is not None:
                    ctx.stats["styled_runs"] = ctx.stats.get("styled_runs", 0) + 1
                pos = sm.end()
            out.append(md_escape(piece[pos:]))
        else:
            out.append(md_escape(piece))
    return "".join(out)


_EMPH_KIND = {"i": "i", "em": "i", "b": "b", "strong": "b"}


def _merge_runs(children):
    """`<i>Dendrocalamus ha</i><i>miltonii</i>` (one word, hyphenated across a PDF
    line) -> one run. Rendered apart it reads "*Dendrocalamus ha**miltonii*", and
    pandoc takes the "**" for bold. A soft hyphen between the runs does not count."""
    out = []
    for c in children:
        if isinstance(c, str) and not c.replace("­", "").replace("￾", ""):
            if out and not isinstance(out[-1], str):
                continue                      # dropped like fix_text would
        if (not isinstance(c, str) and out and not isinstance(out[-1], str)
                and _EMPH_KIND.get(c.tag) and _EMPH_KIND.get(c.tag) == _EMPH_KIND.get(out[-1].tag)):
            merged = _Node(out[-1].tag, out[-1].attrs)
            merged.children = out[-1].children + c.children
            out[-1] = merged
            continue
        out.append(c)
    return out


def _join_runs(parts):
    """Join rendered pieces; where one ends in the delimiter the next starts with
    ("*a*" + "*b*", e.g. a marker tag beside a style recovered from the PDF),
    fuse the two runs so no "**" appears mid-word."""
    out = ""
    for p in parts:
        m = re.search(r"(?<![*\\\s])(\*{1,3})$", out)
        if m and p.startswith(m.group(1)) and not p[len(m.group(1)):][:1] in ("*", " ", ""):
            out, p = out[:m.start()], p[len(m.group(1)):]
        out += p
    return out


def render_inline(node, ctx):
    if isinstance(node, str):
        return _text_md(node, ctx)
    tag = node.tag
    if tag in ("content-ref", "img", "hr", "script", "style"):
        return ""
    if tag == "br":
        return " "
    if tag == "math":
        return math_md(plain_text(node), node.attrs.get("display") == "block")
    if tag == "code":
        code = plain_text(node).replace("`", "'")
        return f"`{code}`" if code.strip() else ""

    def inner(**changes):
        sub = _Ctx(**{**ctx.__dict__, **changes})
        return _join_runs([render_inline(c, sub) for c in _merge_runs(node.children)])

    if tag in ("i", "em"):
        return inner() if ctx.no_italic else _wrap("*", inner(styled=True))
    if tag in ("b", "strong"):
        return inner() if ctx.heading or ctx.no_bold else _wrap("**", inner(styled=True))
    if tag in ("sup", "sub"):
        if ctx.script:
            return inner()            # <sup><sup>1</sup></sup> from double-escaped OCR text
        content = inner(styled=True, script=tag).strip()
        if not content:
            return ""
        if NOTE_TOKEN.search(content) or "[^" in content:
            return content
        delim = "^" if tag == "sup" else "~"
        return delim + content.replace(" ", "\\ ") + delim
    if tag in ("u", "small", "mark"):
        content = inner()
        cls = {"u": "underline", "small": "small", "mark": "mark"}[tag]
        return f"[{content}]{{.{cls}}}" if content.strip() else content
    if tag == "a":
        content = inner()
        href = node.attrs.get("href", "")
        if keep_link(href, plain_text(node)):
            return f"[{content}]({quote(clean_href(href), safe=':/?#=&%~+@!$;,()')})"
        if ctx.stats is not None and href and not href.startswith("#"):
            ctx.stats["links_dropped"] = ctx.stats.get("links_dropped", 0) + 1
        return content
    return inner()


def _style_coverage(html, ctx):
    """(italic, bold) share of a block's characters, from marker's tags and the
    styles recovered from the PDF fonts. A block that is mostly italic is an
    italic block (dedication, epigraph); one that is mostly bold is set in a bold
    body font or is a lead paragraph: either way not a series of emphases."""
    counts = {"total": 0, "italic": 0, "bold": 0}

    def walk(node, italic, bold):
        if isinstance(node, str):
            n = len(re.sub(r"\s+", "", node))
            counts["total"] += n
            if italic:
                counts["italic"] += n
            if bold:
                counts["bold"] += n
            if ctx.style_re is not None and not (italic and bold):
                for sm in ctx.style_re.finditer(node):
                    style = ctx.styles.get(re.sub(r"\s+", " ", sm.group(0)))
                    k = len(re.sub(r"\s+", "", sm.group(0)))
                    if style == "italic" and not italic:
                        counts["italic"] += k
                    elif style == "bold" and not bold:
                        counts["bold"] += k
            return
        if node.tag in ("math", "content-ref", "img"):
            return
        for child in node.children:
            walk(child, italic or node.tag in ("i", "em"), bold or node.tag in ("b", "strong"))

    walk(parse_html(html), False, False)
    total = counts["total"] or 1
    return counts["italic"] / total, counts["bold"] / total


def inline_md(html, ctx):
    md = render_inline(parse_html(html), ctx)
    md = re.sub(r"[ \t\r\n]+", " ", md).strip()
    return autolink(md)


# --------------------------------------------------------------------------- safe HTML (tables)

_TABLE_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption", "b", "i", "em",
               "strong", "sup", "sub", "br", "math", "span", "p", "u", "small"}
_KEEP_ATTRS = {"td": ("colspan", "rowspan"), "th": ("colspan", "rowspan"), "math": ("display",)}


def safe_html(node):
    """Re-serialise an HTML subtree as well-formed XHTML with a tag whitelist."""
    if isinstance(node, str):
        return htmllib.escape(fix_text(node), quote=False)
    inner = "".join(safe_html(c) for c in node.children)
    tag = node.tag
    if tag not in _TABLE_TAGS:
        return inner
    if tag == "math":
        simple = None if node.attrs.get("display") == "block" else simple_math(clean_tex(plain_text(node)))
        if simple:
            return "".join(f"<{k}>{htmllib.escape(t, quote=False)}</{k}>" if k else htmllib.escape(t, quote=False)
                           for k, t in simple)
        return f'<math display="{htmllib.escape(node.attrs.get("display") or "inline")}">' \
               f"{htmllib.escape(clean_tex(plain_text(node)), quote=False)}</math>"
    if tag == "br":
        return "<br/>"
    attrs = "".join(f' {k}="{htmllib.escape(str(node.attrs[k]))}"'
                    for k in _KEEP_ATTRS.get(tag, ()) if node.attrs.get(k))
    return f"<{tag}{attrs}>{inner}</{tag}>"


def _find(node, tag):
    if isinstance(node, str):
        return None
    if node.tag == tag:
        return node
    for c in node.children:
        hit = _find(c, tag)
        if hit is not None:
            return hit
    return None


TABLE_NOTE_START = re.compile(r"\s*(notes?|sources?|quellen?|anmerkungen?|anm\.)\s*:", re.I)


def _shredded_table(html):
    """marker read the cells a few letters at a time ("W<br>k<br>in<br>b<br>i ..." for
    "Weak sustainability"), as it does with tables set sideways."""
    cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", html, re.S)
    broken = [c for c in cells if len(re.findall(r"<br\s*/?>", c)) >= 3]
    frags = [f for c in broken for f in (html_plain(x).strip() for x in re.split(r"<br\s*/?>", c)) if f]
    return len(broken) >= 3 and len(frags) >= 20 and sum(len(f) <= 2 for f in frags) >= 0.6 * len(frags)


# A cell line that starts a new item rather than continuing the previous line:
# bullets, "1) ...", "a) ...", a dash used as a bullet.
_CELL_ITEM = re.compile(r"^\s*(?:[" + "".join(BULLETS) + r"■□▫►▶✓✔➢→]|[-–—]\s|\(?\d{1,2}[.)]\s|\(?[a-z]\)\s)")
_CELL_VALUE = re.compile(r"^\s*[(\[~±+\-−–]*\d")
_LINE_LABEL = re.compile(r"\s*(?:[" + "".join(BULLETS) + r"■□▪►▶✓✔➢–—-]\s|\(?(?:[A-Za-z]\.)?\d{1,2}(?:\.\d{1,2})+\.?\s"
                         r"|\(?\d{1,2}[.)]\s|\(?[a-z]\)\s|[A-Z]\.\d)")
_SUSPENDED_HYPHEN = re.compile(r"(und|oder|bzw\.?|sowie|bis|and|or|to)\b", re.I)


def _unwrap_cells(xhtml):
    """marker puts a <br> at every line end of a cell, so a cell keeps the PDF's
    column width (one word per line when the PDF's text layer has a line per word).
    The lines are re-joined so the reader can wrap them to its screen. A break stays
    before a bullet or numbered item and between stacked values ("4.180 kJ (25 °C)"
    over "4.191 kJ (10 °C)")."""
    def join(m):
        lines = m.group(2).split("<br/>")
        out = lines[0]
        for nxt in lines[1:]:
            prev, a, b = out, html_plain(out), html_plain(nxt)
            if not a or not b:
                out = prev + nxt                        # an empty line: no break, no space
            elif _CELL_ITEM.match(b) or (_CELL_VALUE.match(a) and _CELL_VALUE.match(b) and not a.endswith(",")):
                out = prev + "<br/>" + nxt
            elif re.search(r"[^\W\d_]-$", a) and _SUSPENDED_HYPHEN.match(b):
                out = prev.rstrip() + " " + nxt.lstrip()      # "Sozial- und Bildungssystem"
            elif re.search(r"[^\W\d_]-$", a) and re.match(r"[a-zäöüß]", b):
                out = re.sub(r"-(\s*(?:</[a-z]+>\s*)*)$", r"\1", prev.rstrip()) + nxt.lstrip()   # hyphenated word
            elif a.endswith("/") or re.search(r"\w-$", a):
                out = prev.rstrip() + nxt.lstrip()      # URLs, "and/or", "Data-Driven"
            else:
                out = prev.rstrip() + " " + nxt.lstrip()
        return m.group(1) + out.strip() + m.group(3)

    return re.sub(r"(<t[hd]\b[^>]*>)(.*?)(</t[hd]>)", join, xhtml, flags=re.S)


def _fix_overspan(table):
    """A header cell marker gave one column too many ("Economic focus" colspan=2 over
    a single column) adds an empty column to the whole table. When the other rows
    agree on fewer columns, the extra span is taken off again. Tables with rowspans
    are left alone: their row widths do not add up this simply."""
    rows, stack = [], [table]
    while stack:
        n = stack.pop()
        if isinstance(n, str):
            continue
        if n.tag == "tr":
            rows.append([c for c in n.children if not isinstance(c, str) and c.tag in ("td", "th")])
        else:
            stack.extend(reversed(n.children))

    def span(c, key="colspan"):
        try:
            return max(1, int(c.attrs.get(key) or 1))
        except ValueError:
            return 1

    if len(rows) < 3 or any(span(c, "rowspan") > 1 for r in rows for c in r):
        return
    widths = [sum(span(c) for c in r) for r in rows]
    common = max(set(widths), key=widths.count)
    if widths.count(common) < len(rows) / 2 or max(widths) == common:
        return
    for r, w in zip(rows, widths):
        excess = w - common
        for c in reversed(r):
            if excess <= 0:
                break
            cut = min(excess, span(c) - 1)
            if cut:
                c.attrs["colspan"] = str(span(c) - cut) if span(c) - cut > 1 else None
                excess -= cut


def _table_columns(table):
    best = 0
    stack = [table]
    while stack:
        n = stack.pop()
        if isinstance(n, str):
            continue
        if n.tag == "tr":
            cols = 0
            for c in n.children:
                if not isinstance(c, str) and c.tag in ("td", "th"):
                    try:
                        cols += int(c.attrs.get("colspan") or 1)
                    except ValueError:
                        cols += 1
            best = max(best, cols)
        else:
            stack.extend(n.children)
    return best


# --------------------------------------------------------------------------- items

@dataclass
class Item:
    kind: str                 # heading para quote list figure table equation footnote caption box code
    page: int
    bbox: tuple
    html: str = ""
    btype: str = ""
    level: int = 0            # heading: marker's level, then the normalised level
    caption: "Item" = None
    children: list = field(default_factory=list)   # list: li htmls; box: items
    boxes: list = field(default_factory=list)      # list: each li's bbox
    numbering: tuple = None                        # ordered list: (style, first, last), set when rendered
    images: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)      # (note_id, html) defined after this item
    affiliations: list = field(default_factory=list)  # note htmls shown as a block after a byline
    legend: list = field(default_factory=list)        # table: note htmls shown under the table
    drawn: bool = False                                # table/equation: shown as the picture from the PDF
    alt: str = ""                                      # equation shown as picture: its text-layer text
    md: str = ""

    @property
    def text(self):
        return html_plain(self.html)


def _norm_bbox(bbox, page_bbox, frame=None):
    """Page fractions of marker's box. With `frame` (dx, dy, w, h: the PDF's visible
    area within marker's page box) relative to that area, as the analyzer works."""
    px0, py0, px1, py1 = page_bbox
    w, h = (px1 - px0) or 1.0, (py1 - py0) or 1.0
    if frame:
        px0, py0 = px0 + frame[0], py0 + frame[1]
        w, h = frame[2] or 1.0, frame[3] or 1.0
    x0, y0, x1, y1 = bbox
    return ((x0 - px0) / w, (y0 - py0) / h, (x1 - px0) / w, (y1 - py0) / h)


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _contained(inner, outer):
    """Fraction of `inner`'s area that lies inside `outer`."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return w * h / area


_CANON_MAP = str.maketrans({"‘": "'", "’": "'", "‚": "'", "′": "'", "“": '"', "”": '"', "„": '"', "″": '"',
                            "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-", "\u00a0": " "})


def _canon(word):
    """Comparison form: ligatures, quote/dash styles and hyphens do not count."""
    return unicodedata.normalize("NFKC", fix_text(word)).translate(_CANON_MAP).replace("-", "")


def _fold(word):
    """OCR look-alikes compare equal: accents dropped, digit 0 as letter o."""
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).replace("0", "o")


def _word_edits(iw, i1, a, b):
    """Character edits between marker's text `a` (words iw[i1:...]) and the text
    layer's `b`, as whole-word replacements [(old_word, new_word, nth_occurrence)].
    Edits that touch only spacing or span two words are left alone."""
    starts, pos = [], 0
    for w in a.split(" "):
        starts.append(pos)
        pos += len(w) + 1
    words = a.split(" ")
    new_words = list(words)
    for op, x1, x2, y1, y2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal" or not (a[x1:x2] + b[y1:y2]).strip():
            continue
        while x2 > x1 and a[x2 - 1] == " ":         # "3 " -> "☺": the space is not the edit
            x2 -= 1
        while x1 < x2 and a[x1] == " ":
            x1 += 1
        k = max(i for i, st in enumerate(starts) if st <= x1) if x1 < len(a) else len(words) - 1
        if x2 > starts[k] + len(words[k]) or " " in b[y1:y2].strip():
            return []                                         # spans words: unsafe
        off = x1 - starts[k] - (len(words[k]) - len(new_words[k]))
        new_words[k] = new_words[k][:off] + b[y1:y2].strip() + new_words[k][off + (x2 - x1):]
    edits = []
    for k, (old, new) in enumerate(zip(words, new_words)):
        if old != new and new:
            nth = sum(1 for w in iw[:i1 + k] if w == old)
            edits.append((old, new, nth))
    return edits


def _replace_nth_word(html, old, new, nth):
    """Replace the nth whitespace-delimited occurrence of `old` in the text of
    `html` (not in tags, not in <math>), if the word count is unambiguous."""
    pat = re.compile(r"(?<!\S)" + re.escape(htmllib.escape(old, quote=False)) + r"(?=[\s<]|$)")
    parts = re.split(r"(<[^>]+>)", html)
    hits, in_math = [], 0
    for i, part in enumerate(parts):
        if part.startswith("<"):
            m = re.match(r"<(/?)math\b", part, re.I)
            if m:
                in_math = max(0, in_math + (-1 if m.group(1) else 1))
            continue
        if not in_math:
            hits.extend((i, m.start(), m.end()) for m in pat.finditer(part))
    if nth >= len(hits):
        return html, False
    i, st, en = hits[nth]
    parts[i] = parts[i][:st] + htmllib.escape(new, quote=False) + parts[i][en:]
    return "".join(parts), True


def _heading_level(html):
    m = re.search(r"<h([1-6])", html or "")
    return int(m.group(1)) if m else 2


_REF_LABEL = re.compile(r"\s*\[?(\d{1,4})[.\])]\s")


def _match_key(text):
    """Letters and digits only, lower case, accents and ligatures folded: marker's text
    and the PDF's lines then compare equal despite quote, dash and spacing styles."""
    text = unicodedata.normalize("NFKD", fix_text(text))
    return "".join(c for c in text.lower() if c.isalnum() and not unicodedata.combining(c))


def _text_offsets(html):
    """(key, offsets): _match_key of the text of `html` and, per key character, its
    index in `html`. For finding a text position in markup."""
    chars, offsets = [], []
    for m in re.finditer(r"<[^>]*>|&#?\w+;|.", html, re.S):
        tok = m.group(0)
        if tok.startswith("<"):
            continue
        for c in _match_key(htmllib.unescape(tok)):
            chars.append(c)
            offsets.append(m.start())
    return "".join(chars), offsets


def _split_block(html, cut):
    """`<li ...>a b</li>` (or <p>) split at index `cut`, between a and b, into two."""
    head = re.match(r"\s*<(li|p)\b[^>]*>", html)
    if not head:
        return html[:cut].rstrip(), html[cut:]
    return html[:cut].rstrip() + f"</{head.group(1)}>", head.group(0).strip() + html[cut:]


def _join_blocks(a, b):
    """`<li>a</li>` + `<li>b</li>` -> `<li>a b</li>`; a hyphen at a's end joins the word."""
    a = re.sub(r"\s*</(li|p)>\s*$", "", a)
    b = re.sub(r"^\s*<(li|p)\b[^>]*>", "", b)
    a = a.rstrip()
    if a.endswith("-") and len(a) > 1 and a[-2].isalpha() and re.match(r"\s*[a-z]", html_plain(b)):
        return a[:-1] + b.lstrip()
    return a + ("" if a.endswith(("/", "-")) else " ") + b.lstrip()   # URLs, DOIs


class Converter:
    def __init__(self, doc, analyzer=None, out_dir=".", image_subdir="images", drop_cover=True):
        self.doc = doc
        self.an = analyzer
        self.out_dir = out_dir
        self.image_subdir = image_subdir
        self.drop_cover = drop_cover
        self.stats = {}
        self.title = None
        self._style_cache = {}
        self._fig_count = 0
        self._page_texts = {}    # page -> [(kind, bbox, text)] of text blocks, for figure crops
        self._page_floats = {}   # page -> [bbox] of figures and tables
        self._page_frame = None  # page being collected: its visible area in marker's coordinates

    # ---- collection

    def _collect(self):
        items = []
        self.page_count = 0
        for pidx, page in enumerate(self.doc.get("children") or []):
            m = re.match(r"/page/(\d+)/", page.get("id", ""))
            pnum = int(m.group(1)) if m else pidx
            self.page_count = max(self.page_count, pnum + 1)
            pb = page.get("bbox") or [0, 0, 1, 1]
            self._page_frame = None
            if self.an is not None:
                try:
                    dx, dy, w, h, mw, mh = self.an.visible_frame(pnum)
                    pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                    if abs(mw - pw) < 1 and abs(mh - ph) < 1 and abs(dx) + abs(dy) + abs(w - pw) + abs(h - ph) > 1:
                        self._page_frame = (dx, dy, w, h)     # marker's page is the MediaBox, cropped
                except Exception:
                    pass
            for blk in page.get("children") or []:
                items.extend(self._from_block(blk, pnum, pb))
        return items

    def _from_block(self, blk, pnum, pb):
        bt = blk.get("block_type", "")
        html = restore_tags(blk.get("html") or "")
        bbox = _norm_bbox(blk.get("bbox") or pb, pb, self._page_frame)
        kids = blk.get("children") or []
        if bt in DROP_TYPES:
            return []
        if bt in ("FigureGroup", "PictureGroup", "TableGroup"):
            main, captions, rest = None, [], []
            for k in kids:
                kt = k.get("block_type")
                if main is None and kt in IMAGE_TYPES | {"Table", "Form"}:
                    main = self._from_block(k, pnum, pb)
                elif kt == "Caption":
                    html_k = restore_tags(k.get("html") or "")
                    if captions and CAPTION_LABEL.match(html_plain(html_k)):
                        # "Table 1.2-4: ..." grouped with Table 1.2-3: a caption of its
                        # own, for the next uncaptioned table.
                        rest.extend(self._from_block(k, pnum, pb))
                    else:
                        captions.append(html_k)
                else:
                    rest.extend(self._from_block(k, pnum, pb))
            if not main:
                return rest
            head = main[0]
            if captions:
                head.caption = Item("caption", pnum, bbox, " ".join(captions), "Caption")
            return main + rest
        if bt == "ListGroup":
            lis = [restore_tags(k.get("html") or "") for k in kids] or [html]
            boxes = [_norm_bbox(k.get("bbox") or pb, pb, self._page_frame) for k in kids] or [bbox]
            return [Item("list", pnum, bbox, " ".join(lis), bt, children=lis, boxes=boxes)]
        if kids and bt not in PARA_TYPES | IMAGE_TYPES | {"Table", "Form", "Caption", "Footnote",
                                                         "SectionHeader", "Equation", "Code"}:
            out = []
            for k in kids:
                out.extend(self._from_block(k, pnum, pb))
            return out
        if bt in IMAGE_TYPES:
            return [Item("figure", pnum, bbox, html, bt, images=dict(blk.get("images") or {}))]
        if bt in ("Table", "Form"):
            return [Item("table", pnum, bbox, html, bt, images=dict(blk.get("images") or {}))]
        kind = {"SectionHeader": "heading", "Caption": "caption", "Footnote": "footnote",
                "Equation": "equation", "Code": "code"}.get(bt, "para")
        item = Item(kind, pnum, bbox, html, bt)
        if kind == "heading":
            item.level = _heading_level(html)
        if not item.text and kind != "equation":
            return []
        return [item]

    def _count(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + n

    # ---- PDF-assisted repairs

    def _text_layer_fix(self, items):
        """marker re-reads some lines with OCR even on born-digital pages, which can
        garble characters ("3" for "☺", "rn" for "m"). Align each block with the PDF
        text layer and take the text layer's characters where a word differs
        slightly. Ligatures, quote styles and hyphenation differences are ignored."""
        if self.an is None:
            return
        try:
            if not self.an.is_born_digital():
                return
        except Exception:
            return
        by_page = {}
        for it in items:
            if it.kind in ("para", "heading", "caption", "list", "footnote"):
                by_page.setdefault(it.page, []).append(it)
        for page, its in by_page.items():
            try:
                # List bullets are markup in marker's text: as words they would make the
                # last word of an item and the next item's first one a two-word edit.
                words = [fix_text(w) for w in self.an.page_words(page) if w not in BULLETS]
            except Exception:
                continue
            if not words:
                continue
            page_text = " ".join(words)
            page_canon = [_canon(w) for w in words]
            for it in its:
                iw = it.text.split()
                if not iw:
                    continue
                item_canon = [_canon(w) for w in iw]
                # Anchor at the longest exact run, then align only around it: short
                # blocks of common words would otherwise match anywhere on the page.
                anchor = difflib.SequenceMatcher(None, item_canon, page_canon, autojunk=False).find_longest_match(
                    0, len(item_canon), 0, len(page_canon))
                if anchor.size < max(2, 0.3 * len(iw)):
                    continue
                j0 = max(0, anchor.b - anchor.a - 3)
                j1 = min(len(words), anchor.b + len(iw) - anchor.a + 3)
                sm = difflib.SequenceMatcher(None, item_canon, page_canon[j0:j1], autojunk=False)
                for op, i1, i2, j1_, j2_ in sm.get_opcodes():
                    j1, j2 = j0 + j1_, j0 + j2_
                    while i2 > i1 + 1 and iw[i2 - 1] in BULLETS:     # "tempera- ·" | "temperature."
                        i2 -= 1
                    if op != "replace" or i2 - i1 > 3:
                        continue
                    if i1 == 0 or i2 == len(iw):
                        # At the block's edges the window's context words join the edit:
                        # take the adjacent run of page words that matches best.
                        target = "".join(item_canon[i1:i2])
                        runs = [(j2 - k, j2) if i1 == 0 else (j1, j1 + k) for k in range(1, min(4, j2 - j1) + 1)]
                        j1, j2 = max(runs, key=lambda r: difflib.SequenceMatcher(
                            None, target, "".join(page_canon[r[0]:r[1]])).ratio())
                    if j2 - j1 > 3:
                        continue
                    a, b = " ".join(iw[i1:i2]), " ".join(words[j1:j2])
                    if re.search(r"[\\^_{}$]", a) or re.search(r"[\ufffd\ue000-\uf8ff]", b) or a in page_text:
                        continue
                    ca, cb = _canon(a).replace(" ", ""), _canon(b).replace(" ", "")
                    if not ca or not cb or ca == cb:
                        continue
                    if re.sub(r"[\W_]", "", ca) == re.sub(r"[\W_]", "", cb) and re.sub(r"[\W_]", "", ca):
                        continue          # punctuation only (block edges, marker's own spacing)
                    same_len_typo = len(ca) == len(cb) and sum(x != y for x, y in zip(ca, cb)) <= max(1, len(ca) // 4)
                    if not same_len_typo and difflib.SequenceMatcher(None, ca, cb).ratio() < 0.6:
                        continue
                    for old, new, nth in _word_edits(iw, i1, a, b):
                        if it.kind == "list":
                            # Lists render from their items: edit the item holding the nth occurrence.
                            done = False
                            for k, li in enumerate(it.children):
                                it.children[k], done = _replace_nth_word(li, old, new, nth)
                                if done:
                                    break
                                nth -= len(re.findall(r"(?<!\S)" + re.escape(htmllib.escape(old, quote=False))
                                                      + r"(?=[\s<]|$)", re.sub(r"<math\b.*?</math>", "", li, flags=re.S)))
                            it.html = " ".join(it.children)
                        else:
                            it.html, done = _replace_nth_word(it.html, old, new, nth)
                        if done:
                            self._count("text_layer_corrections")

    def _ligature_fix(self, items):
        """Ligatures the PDF's text layer maps to their first letter only ("Te", "efects",
        "food" for "The", "effects", "flood"), and word spaces it leaves out where the PDF
        moves the pen instead ("WaterAbstraction"): marker reads that text, so its words
        carry the same faults. The analyzer works both out from glyph positions."""
        if self.an is None:
            return
        for page in sorted({it.page for it in items}):
            for source, stat in ((self.an.ligature_repairs, "ligatures_restored"),
                                 (self.an.glued_words, "spaces_restored")):
                try:
                    repairs = source(page)
                except Exception:
                    continue
                if repairs:
                    self._word_repairs(items, page, repairs, stat)

    def _word_repairs(self, items, page, repairs, stat):
        """Replaces whole words of marker's text on one page: [(old, new)]."""
        pattern = re.compile(r"(?<![\w&])(" + "|".join(re.escape(htmllib.escape(old, quote=False))
                                                      for old, _ in repairs) + r")(?!\w)")
        table = {htmllib.escape(old, quote=False): htmllib.escape(new, quote=False) for old, new in repairs}

        def fix(html):
            parts = re.split(r"(<math\b.*?</math>|<[^>]+>)", html, flags=re.S)
            for k in range(0, len(parts), 2):
                parts[k], n = pattern.subn(lambda m: table[m.group(1)], parts[k])
                if n:
                    self._count(stat, n)
            return "".join(parts)

        for it in items:
            if it.page != page:
                continue
            it.html = fix(it.html)
            it.children = [fix(c) if isinstance(c, str) else c for c in it.children]
            if it.caption is not None:
                it.caption.html = fix(it.caption.html)

    def _table_text_fix(self, items):
        """Table cells against the text layer: marker drops range dots ("40 2" for
        "40 ... 2", "0.1 1" for "0.1 ... 1") and misreads subscripted formulas
        ("N," for "N2"). Only edits with an exact match on both sides are taken."""
        if self.an is None:
            return
        try:
            if not self.an.is_born_digital():
                return
        except Exception:
            return
        for it in items:
            if it.kind != "table":
                continue
            try:
                words = [fix_text(w) for w in self.an.region_words(it.page, it.bbox)]
            except Exception:
                continue
            if not words:
                # Text on a born-digital page that the PDF does not have is marker's OCR
                # of a drawing (structural formulas etc.): the picture is the reliable copy.
                it.drawn = len(it.text) >= 20
                continue
            parts = re.split(r"(<[^>]+>)", it.html)
            slots, in_math = [], 0          # (part index, start, end) of each word outside tags/math
            for i, part in enumerate(parts):
                if part.startswith("<"):
                    m = re.match(r"<(/?)math\b", part, re.I)
                    if m:
                        in_math = max(0, in_math + (-1 if m.group(1) else 1))
                    continue
                if not in_math:
                    slots.extend((i, m.start(), m.end()) for m in re.finditer(r"\S+", part))
            # Whole words only: a word split by <sub>/<sup> tags cannot be aligned.
            tw = [htmllib.unescape(parts[i][st:en]) for i, st, en in slots]
            ca, cb = [_canon(w).lower() for w in tw], [_canon(w).lower() for w in words]
            edits = []                       # (slot index, new text)
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ca, cb, autojunk=False).get_opcodes():
                left = i1 > 0 and j1 > 0 and ca[i1 - 1] == cb[j1 - 1]
                right = i2 < len(ca) and j2 < len(cb) and ca[i2] == cb[j2]
                if op == "insert" and left and right and j2 - j1 == 1 and words[j1] in ELLIPSES:
                    edits.append((i1 - 1, tw[i1 - 1] + " " + words[j1]))
                elif op == "replace":
                    # The first word of the run next to a matching left word, the last
                    # one next to a matching right word: "N," -> "N2", "CŌ," -> "CO2".
                    pairs = ([(i1, j1)] if left else []) + ([(i2 - 1, j2 - 1)] if right else [])
                    for i, j in dict(pairs).items():
                        a, b = _fold(ca[i]), _fold(cb[j])
                        diff = [k for k, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else None
                        # Short words: up to half the letters; longer ones: one punctuation
                        # mark misread ("Ca(OH)," for "Ca(OH)2", "104.3*" for "104.3°").
                        if (diff and a[:1] == b[:1]
                                and (len(a) <= 4 and len(diff) <= max(1, len(a) // 2)
                                     or len(diff) == 1 and not a[diff[0]].isalnum())
                                and not re.search(r"[\ufffd\ue000-\uf8ff]", words[j])):
                            edits.append((i, words[j]))
            for k, new in sorted(edits, reverse=True):
                i, st, en = slots[k]
                parts[i] = parts[i][:st] + htmllib.escape(new, quote=False) + parts[i][en:]
                self._count("text_layer_corrections")
            if edits:
                it.html = "".join(parts)

    def _math_fix(self, items):
        """marker reads formulas with an OCR model from the page image, even on
        born-digital pages, and misreads small scripts: \\Delta_{yap} for ∆vap,
        H_2O^+ for H3O+, K_{...} for Kw. Align each block (formulas flattened to
        plain text) with the text layer and take its letters and digits where a
        formula differs. A displayed equation that still differs (e.g. arrows the
        text layer lacks) is shown as the picture from the PDF instead."""
        if self.an is None:
            return
        try:
            if not self.an.is_born_digital():
                return
        except Exception:
            return
        layers = {}

        def page_layer(page):
            if page not in layers:
                try:
                    words = [fix_text(w) for w in self.an.page_words(page) if w not in BULLETS]
                except Exception:
                    words = []
                layers[page] = _TextLayer("".join(words))
            return layers[page]

        for it in items:
            if it.kind not in ("para", "list", "caption", "footnote", "equation", "table"):
                continue
            if it.kind in ("equation", "table"):
                # Padded: marker's boxes tend to cut off subscripts below the line.
                region = (it.bbox[0] - 0.004, it.bbox[1] - 0.006, it.bbox[2] + 0.004, it.bbox[3] + 0.006)
                try:
                    layer = _TextLayer("".join(fix_text(w) for w in self.an.region_words(it.page, region)))
                except Exception:
                    continue
            else:
                layer = page_layer(it.page)
            if not layer.text:
                continue
            if it.kind == "list":
                it.children = [self._math_fix_html(li, layer)[0] for li in it.children]
                it.html = " ".join(it.children)
                continue
            it.html, mismatch = self._math_fix_html(it.html, layer)
            if mismatch and it.kind == "equation":
                it.drawn = True
                it.alt = " ".join(fix_text(w) for w in self.an.region_words(it.page, region))
                self._count("equations_as_images")

    def _math_fix_html(self, html, page):
        """-> (html, mismatch): formulas in `html` patched from the text layer `page`
        (a _TextLayer); mismatch if a formula still contradicts it afterwards."""
        if "<math" not in html:
            return html, False
        texs = [m.group(2) for m in _MATH_ELEM.finditer(html)]
        chars, spans = _projection(html)
        edits = {}                                 # math# -> [(start, end, new)]
        for lo, ops in page.align(chars, spans):
            proj = page.proj
            for op, i1, i2, j1, j2 in ops:
                if op != "replace" or i2 - i1 > 3 or j2 - j1 > 3:
                    continue
                left = i1 > 0 and j1 > 0 and proj[i1 - 1] == page.folded[j1 - 1]
                right = i2 < len(proj) and j2 < len(page.folded) and proj[i2] == page.folded[j2]
                origins = [o for _, o in chars[lo + i1:lo + i2]]
                if not (left and right) or None in origins or len({o[0] for o in origins}) != 1:
                    continue                       # not (only) literal characters of one formula
                k, positions = origins[0][0], [o[1] for o in origins]
                new = page.text[j1:j2]
                if isinstance(positions[0], tuple):
                    # One symbol for another: "{}^{\\bullet}C" where the PDF has "°C".
                    if len(positions) == 1 and new in _SYMBOL_TEX:
                        edits.setdefault(k, []).append((*positions[0], "\\" + _SYMBOL_TEX[new] + " "))
                    continue
                if positions != list(range(positions[0], positions[0] + len(positions))):
                    continue
                old = texs[k][positions[0]:positions[-1] + 1]
                if re.fullmatch(r"[A-Za-z0-9.]+", old) and re.fullmatch(r"[A-Za-z0-9]+", new):
                    edits.setdefault(k, []).append((positions[0], positions[-1] + 1, new))
        if edits:
            parts, pos = [], 0
            for k, m in enumerate(_MATH_ELEM.finditer(html)):
                tex, prev_st = m.group(2), len(m.group(2)) + 1
                # Neighbouring formulas' context windows overlap: the same edit can be
                # found twice. Apply each once, and none that overlaps another.
                for st, en, new in sorted(set(edits.get(k, [])), reverse=True):
                    if en > prev_st:
                        continue
                    tex, prev_st = tex[:st] + new + tex[en:], st
                    self._count("formula_corrections")
                parts += [html[pos:m.start()], m.group(1), tex, m.group(3)]
                pos = m.end()
            html = "".join(parts) + html[pos:]
            chars, spans = _projection(html)
        # Still contradicting the text layer inside a formula? Letters and digits always
        # count; symbols only where the text layer has no symbol-font junk ("I ¼ T ð2Þ").
        trusted = not _SYMBOL_JUNK.search(page.text)
        mismatch = False
        for lo, ops in page.align(chars, spans):
            for op, i1, i2, j1, j2 in ops:
                if op == "equal" or not any(lo + i1 < en and (lo + i2 > st if i2 > i1 else lo + i1 > st)
                                            for st, en in spans):
                    continue
                changed = _SYMBOL_JUNK.sub("", re.sub(r"[\s.,;:()]", "", page.proj[i1:i2] + page.folded[j1:j2]))
                if re.search(r"\w", changed) or (changed and trusted):
                    mismatch = True
        return html, mismatch

    @staticmethod
    def _apply_scripts(html, patterns):
        parts = re.split(r"(<[^>]+>)", html)
        depth, hits = 0, 0
        for i, part in enumerate(parts):
            if part.startswith("<"):
                m = re.match(r"<(/?)(sup|sub|math)\b", part, re.I)
                if m:
                    depth = max(0, depth + (-1 if m.group(1) else 1))
                continue
            if depth or not part:
                continue
            for pattern, kind in patterns:
                part, n = pattern.subn(lambda m: f"{m.group(1)}<{kind}>{m.group(2)}</{kind}>", part)
                hits += n
            parts[i] = part
        return "".join(parts), hits

    def _scripts(self, items):
        """Sub/superscripts flattened by the text layer ("CO2", "model36", "km2")."""
        if self.an is None:
            return
        cache = {}

        def patterns(page):
            if page not in cache:
                try:
                    runs = self.an.script_runs(page)
                except Exception:
                    runs = []
                pats = []
                for prefix, run, kind in sorted(runs, key=lambda r: -len(r[0] + r[1])):
                    tail = r"(?!\d)" if run[-1].isdigit() else r"(?![^\W\d_])" if run[-1].isalpha() else ""
                    pats.append((re.compile("(" + re.escape(prefix) + ") ?(" + re.escape(run) + ")" + tail), kind))
                cache[page] = pats
            return cache[page]

        def fix(it):
            pats = patterns(it.page)
            if not pats:
                return
            it.html, n = self._apply_scripts(it.html, pats)
            if it.kind == "list":
                fixed = [self._apply_scripts(li, pats) for li in it.children]
                it.children = [li for li, _ in fixed]
                n += sum(k for _, k in fixed)
            if n:
                self._count("scripts_recovered", n)

        for it in items:
            if it.kind in ("para", "heading", "list", "caption", "footnote", "table"):
                fix(it)
            if it.caption is not None:
                fix(it.caption)

    def _drop_caps(self, items):
        """Drop caps marker lost: "lobal water scarcity..." -> "Global water scarcity..."."""
        if self.an is None:
            return items
        for page in sorted({it.page for it in items if it.kind == "para"}):
            try:
                caps = self.an.drop_caps(page)
            except Exception:
                continue
            for letter, follow in caps:
                head = follow[:6]
                target = next((it for it in items if it.page == page and it.kind == "para"
                               and it.text.startswith(head)), None)
                if target is None:
                    continue
                target.html = re.sub(r"^((?:\s*<[^>]+>)*\s*)", lambda m: m.group(1) + letter, target.html, count=1)
                # marker sometimes keeps the initial as a block of its own
                items = [it for it in items if not (it.page == page and it.kind == "para" and it.text == letter)]
                self._count("drop_caps_restored")
        return items

    def _page_notes(self, items):
        """Notes at the foot of a page that marker labelled as text ("*email",
        "One contribution of 10 to...") sit between a paragraph and its continuation
        on the next page. Turn them into footnotes so the paragraph can be re-joined."""
        for idx in range(1, len(items)):
            prev = items[idx - 1]
            if prev.kind != "para" or not self._ends_open(prev.text):
                continue
            run, j = [], idx
            while j < len(items):
                c = items[j]
                if not (c.kind == "para" and c.page == prev.page and c.bbox[1] >= max(0.75, prev.bbox[3] - 0.01)
                        and len(c.text) < 400 and min(c.bbox[2], prev.bbox[2]) > max(c.bbox[0], prev.bbox[0])):
                    break
                run.append(c)
                j += 1
            nxt = items[j] if j < len(items) else None
            if run and nxt is not None and nxt.kind == "para" and nxt.text[:1].islower():
                for c in run:
                    c.kind = "footnote"
                self._count("page_notes_detected", len(run))
        return items

    def _drop_decorations(self, items):
        """Publisher logos, licence badges, "Check for updates" buttons: small,
        uncaptioned, and either on the first page or repeated in the same spot on
        several pages. Elsewhere small uncaptioned pictures are content (icons,
        structural formulas in books) and stay."""
        small = lambda it: (it.kind == "figure" and it.caption is None
                            and (it.bbox[2] - it.bbox[0]) * (it.bbox[3] - it.bbox[1]) < DECORATION_MAX_AREA)
        # Size and height on the page, not x: running logos alternate left/right.
        spot = lambda it: (round(it.bbox[2] - it.bbox[0], 2), round(it.bbox[3] - it.bbox[1], 2), round(it.bbox[1], 2))
        first_page = min((it.page for it in items), default=0)
        spots = {}
        for it in items:
            if small(it):
                spots.setdefault(spot(it), set()).add(it.page)
        out, dropped = [], []
        for it in items:
            if small(it) and (it.page == first_page or len(spots[spot(it)]) >= 3
                              or it.bbox[3] < 0.12 or it.bbox[1] > 0.88):     # header/footer art
                self._count("decorations_dropped")
                dropped.append(it)
                continue
            out.append(it)
        # Text that is part of a logo ("HP TODAY") goes with it.
        grow = lambda b: (b[0] - 0.01, b[1] - 0.01, b[2] + 0.01, b[3] + 0.01)
        return [it for it in out if not (it.kind in ("para", "heading") and any(
            d.page == it.page and _contained(it.bbox, grow(d.bbox)) >= 0.7 for d in dropped))]

    def _index_texts(self, items):
        for it in items:
            if it.kind in ("figure", "table"):
                self._page_floats.setdefault(it.page, []).append(it.bbox)
            for t in ([it] + (it.children if it.kind == "box" else [])):
                if isinstance(t, Item) and t.kind in ("para", "heading", "list", "caption", "footnote", "equation"):
                    self._page_texts.setdefault(t.page, []).append((t.kind, t.bbox, t.text))
            if it.caption is not None:
                self._page_texts.setdefault(it.caption.page, []).append(("caption", it.caption.bbox, it.caption.text))

    def _figure_rect(self, it):
        """The crop for a figure: what the PDF really draws there if the analyzer can
        tell, else marker's box shrunk so it does not reach into the caption or body
        text above/below it (marker's boxes often include the caption's first line)."""
        if self.an is not None:
            try:
                # Prose, headings and captions only: short blocks may be figure labels.
                known = [text for kind, _, text in self._page_texts.get(it.page, [])
                         if kind in ("heading", "caption", "footnote") or len(text) >= 40]
                others = [b for b in self._page_floats.get(it.page, []) if b is not it.bbox]
                snapped = self.an.content_rect(it.page, it.bbox, known, others)
            except Exception:
                snapped = None
            if snapped is not None:
                self._count("figures_snapped")
                return snapped
        x0, y0, x1, y1 = (it.bbox[0] - 0.004, it.bbox[1] - 0.004, it.bbox[2] + 0.004, it.bbox[3] + 0.004)
        for kind, tb, _ in self._page_texts.get(it.page, []):
            if min(x1, tb[2]) - max(x0, tb[0]) <= 0.3 * min(x1 - x0, tb[2] - tb[0]):
                continue                      # different column
            if tb[1] >= y1 or tb[3] <= y0:
                continue                      # no vertical overlap
            if kind != "caption" and _contained(tb, it.bbox) >= 0.9:
                continue                      # a label inside the figure
            if (tb[1] + tb[3]) / 2 > (y0 + y1) / 2:
                y1 = min(y1, tb[1] - 0.004)
            else:
                y0 = max(y0, tb[3] + 0.004)
        if y1 - y0 < 0.5 * (it.bbox[3] - it.bbox[1]):
            return (it.bbox[0] - 0.004, it.bbox[1] - 0.004, it.bbox[2] + 0.004, it.bbox[3] + 0.004)
        return (x0, y0, x1, y1)

    # ---- cleanup passes

    @staticmethod
    def _in_margin(it):
        x0, y0, x1, y1 = it.bbox
        # side: e.g. vertical "Downloaded from" stamps
        return y1 < 0.1 or y0 > 0.9 or Converter._in_side_margin(it)

    @staticmethod
    def _in_side_margin(it):
        x0, y0, x1, y1 = it.bbox
        return (x1 < 0.1 or x0 > 0.9) and (x1 - x0) < 0.08

    def _drop_noise(self, items):
        if self.drop_cover and self.an is not None:
            covers = set(self.an.cover_pages())
            if covers:
                items = [it for it in items if it.page not in covers]
                self.stats["cover_sheet_dropped"] = len(covers)
        key = lambda it: re.sub(r"\d+", "#", it.text.lower())
        pages_of = {}
        for it in items:
            if it.kind in ("para", "heading") and len(it.text) <= 250:
                pages_of.setdefault(key(it), set()).add(it.page)
        threshold = max(3, 0.3 * self.page_count)
        repeated = {k for k, pages in pages_of.items() if len(pages) >= threshold}
        # Books change running heads per chapter: in the page margins, three pages suffice.
        repeated_margin = {k for k, pages in pages_of.items() if len(pages) >= 3}
        # ...and then its other occurrences too (e.g. a journal logo's text on the title page).
        margin_keys = {key(it) for it in items if it.kind in ("para", "heading") and self._in_margin(it)}
        # Page margins vary (cropped scans, journals with wide heads): a bare number above
        # or below all other text of its page is a page number wherever it sits.
        extent = {}
        for it in items:
            if it.kind in ("para", "heading", "list", "footnote") and not re.fullmatch(r"\d{1,4}", it.text):
                top, bottom = extent.get(it.page, (1, 0))
                extent[it.page] = (min(top, it.bbox[1]), max(bottom, it.bbox[3]))
        outside = lambda it: it.page in extent and (it.bbox[3] <= extent[it.page][0] + 0.005
                                                    or it.bbox[1] >= extent[it.page][1] - 0.005)
        def running_head(it):
            try:
                return self.an is not None and self.an.is_running_head(it.page, it.bbox, it.text)
            except Exception:
                return False

        out = []
        for it in items:
            if it.kind in ("para", "heading"):
                text = it.text
                sentence = text.endswith(".") and len(text.split()) >= 5
                boilerplate = ((key(it) in repeated_margin and (self._in_margin(it) or (
                                   key(it) in margin_keys and len(text) <= 60)))
                               or (key(it) in repeated and len(pages_of[key(it)]) >= 0.5 * self.page_count
                                   and not sentence)
                               or (self._in_side_margin(it) and DOWNLOAD_STAMP.search(text) is not None))
                page_number = (self._in_margin(it) or outside(it)) and re.fullmatch(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", text, re.I)
                junk = re.fullmatch(r"[\d():,;.\-]{8,}", text) is not None  # e.g. Nature's "1234567890():,;"
                # Headings stay: "Chapter 3" atop each chapter opener recurs like a running head.
                stray_head = it.kind == "para" and len(text) <= 250 and running_head(it)
                if boilerplate or page_number or junk or stray_head:
                    self.stats["running_heads_dropped"] = self.stats.get("running_heads_dropped", 0) + 1
                    continue
            out.append(it)
        return out

    def _drop_figure_labels(self, items):
        """Axis labels and legends of vector charts that marker emitted as text."""
        figs = [it for it in items if it.kind == "figure"]
        if not figs:
            return items
        out = []
        for it in items:
            if it.kind in ("para", "heading") and any(
                    f.page == it.page and _contained(it.bbox, f.bbox) >= 0.9 for f in figs):
                self.stats["figure_labels_dropped"] = self.stats.get("figure_labels_dropped", 0) + 1
                continue
            out.append(it)
        return out

    def _figures_and_captions(self, items):
        merged = []
        for it in items:
            prev = merged[-1] if merged else None
            if (it.kind == "figure" and prev is not None and prev.kind == "figure"
                    and prev.page == it.page and not (prev.caption and it.caption)
                    and (it.bbox[1] - prev.bbox[3] < 0.05 or prev.bbox[0] < it.bbox[2] and it.bbox[0] < prev.bbox[2])):
                prev.bbox = _union(prev.bbox, it.bbox)
                prev.caption = prev.caption or it.caption
                prev.images.update(it.images)
                self.stats["figures_merged"] = self.stats.get("figures_merged", 0) + 1
                continue
            merged.append(it)
        items = merged
        out = list(items)
        for idx, it in enumerate(items):
            if it.kind != "caption":
                continue
            want = "table" if re.match(r"\W*tab", it.text, re.I) else "figure"
            candidates = [items[j] for j in (idx - 1, idx + 1) if 0 <= j < len(items)]
            candidates += sorted((c for c in items if c.page == it.page),
                                 key=lambda c: abs(c.bbox[1] - it.bbox[1]))
            for c in candidates:
                if c.page == it.page and c.kind in (want, "figure", "table") and c.caption is None:
                    if c.kind != want and any(x.kind == want and x.page == it.page and x.caption is None
                                              for x in candidates):
                        continue
                    c.caption = it
                    out.remove(it)
                    break
        return out

    def _boxes(self, items):
        if self.an is None:
            return items
        pages = sorted({it.page for it in items})
        for p in pages:
            on_page = [it for it in items if it.page == p]
            exclude = [it.bbox for it in on_page if it.kind in ("figure", "table")]
            try:
                rects = self.an.box_regions(p, exclude)
            except Exception:
                continue
            text_items = [it for it in on_page if it.kind in ("para", "heading", "list", "equation")]
            for rect in sorted(rects, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1])):
                members = []
                for it in text_items:
                    cx, cy = (it.bbox[0] + it.bbox[2]) / 2, (it.bbox[1] + it.bbox[3]) / 2
                    if rect[0] - 0.01 <= cx <= rect[2] + 0.01 and rect[1] - 0.01 <= cy <= rect[3] + 0.01:
                        members.append(it)
                if not members or len(members) >= max(2, 0.8 * len(text_items)):
                    continue
                if all(m.kind == "heading" for m in members):
                    continue
                box = Item("box", p, rect, children=members)
                pos = items.index(members[0])
                for m in members:
                    items.remove(m)
                    text_items.remove(m)
                items.insert(min(pos, len(items)), box)
                self.stats["boxes"] = self.stats.get("boxes", 0) + 1
        return items

    def _footnotes(self, items):
        flat = []  # (item, container) for reference search, in reading order
        for it in items:
            if it.kind == "box":
                flat.extend(it.children)
            else:
                flat.append(it)
        note_seq = 0
        linked = unlinked = 0
        first_page = min((it.page for it in flat), default=0)
        byline = max((c for c in flat if c.page == first_page and c.kind == "para"),
                     key=lambda c: c.html.count("<sup>"), default=None)
        for it in flat:
            # A contact address set at the end of a caption is the authors', not the figure's.
            cap = it.caption
            m = EMAIL.search(cap.html) if cap is not None and byline is not None else None
            if m and not re.search(r"\w", re.sub(r"<[^>]+>", "", cap.html[m.end():])) and cap.text.strip() != m.group(0):
                cap.html = cap.html[:m.start()].rstrip() + cap.html[m.end():]
                byline.affiliations.append(m.group(0))
                self._count("affiliations")
        for i, it in enumerate(flat[:-1]):
            nxt = flat[i + 1]
            if it.kind == "table" and nxt.kind == "para" and nxt.page == it.page and TABLE_NOTE_START.match(nxt.text):
                # "Notes: All explanatory variables ..." set under a table explains it.
                it.legend.append(nxt.html)
                nxt.kind = "consumed"
                self._count("table_notes")
        legend_of = None     # the table the previous note belonged to
        for idx, note in enumerate(list(flat)):
            if note.kind != "footnote":
                continue
            if note.page == first_page and AFFILIATION.search(note.text) and byline is not None:
                # Affiliations / correspondence: a small block under the author line reads
                # better on an e-reader than a row of note links.
                byline.affiliations.append(note.html)
                note.kind = "consumed"
                self._count("affiliations")
                continue
            html = note.html
            m = re.match(r"\s*(?:<p[^>]*>)?\s*(?:<sup>\s*([^<\s]{1,4})\s*</sup>|([" + re.escape(FOOTNOTE_SYMBOLS)
                         + r"]{1,3})|(\d{1,3})(?=\s))", html)
            mark = (m.group(1) or m.group(2) or m.group(3)) if m else None
            body = html[m.end():] if m else html
            # Notes to a table ("1) ULLMANN (1996)") go under it: they have no anchor in the
            # running text. A run of such notes continues the table even where its marks
            # are combined ("2),3)").
            table = None
            if mark:
                table = next((t for t in flat if t.kind == "table" and t.page == note.page
                              and re.search(r"<sup>[^<]*?(?<![\w])" + re.escape(mark) + r"[^<]*</sup>", t.html)), None)
            if table is None and legend_of is not None and legend_of.page == note.page and (
                    mark or not note.text[:1].isalpha()):
                table = legend_of
            if table is None and mark and not mark.isdigit():
                # "∗Significance of 90%." under a table shown as a picture (its marks are in
                # the image) or one that already has notes.
                table = next((t for t in flat if t.kind == "table" and t.page == note.page and (t.drawn or t.legend)
                              and t.bbox[3] <= note.bbox[1] + 0.01), None)
            legend_of = table
            if table is not None:
                table.legend.append(note.html)
                note.kind = "consumed"
                self._count("table_notes")
                continue
            note_seq += 1
            note_id = f"n{note_seq}"
            token = f"\x10{note_id}\x11"
            owner = None
            if mark:
                patterns = [r"<sup>\s*" + re.escape(mark) + r"\s*</sup>"]
                if not mark.isdigit():
                    patterns.append(r"(?<=[\w.,;:)\]’'])" + re.escape(mark)
                                    + r"(?![\w" + re.escape(FOOTNOTE_SYMBOLS) + "])")
                for pattern in patterns:
                    for scope in (note.page, note.page - 1):
                        owner = next((c for c in flat if c.page == scope and self._place_token(c, pattern, token)), None)
                        if owner:
                            break
                    if owner:
                        break
            by_mark = owner is not None
            if owner is None:
                # Unmarked note: anchor it to the paragraph it interrupted.
                if AFFILIATION.search(note.text) and note.page == first_page:
                    # Affiliations / correspondence notes belong to the byline under the title.
                    owner = next((c for c in flat if c.page == note.page and c.kind == "para"), None)
                if owner is None:
                    # The reference goes at the end of that paragraph (after re-joining).
                    owner = next((c for c in reversed(flat[:idx]) if c.kind == "para"), None)
            if owner is None:
                continue
            owner.notes.append((note_id, body, not by_mark))
            note.kind = "consumed"
            linked += by_mark
            unlinked += not by_mark
        self.stats["footnotes_linked"] = linked
        self.stats["footnotes_anchored_to_paragraph"] = unlinked
        out = []
        for it in items:
            if it.kind == "consumed":
                continue
            if it.kind == "box":
                it.children = [c for c in it.children if c.kind != "consumed"]
            out.append(it)
        return out

    @staticmethod
    def _place_token(cand, pattern, token):
        if cand.kind not in ("para", "quote", "list", "caption", "heading", "equation"):
            return False
        if cand.kind == "list":
            for i, li in enumerate(cand.children):
                new, n = re.subn(pattern, token, li, count=1)
                if n:
                    cand.children[i] = new
                    cand.html = " ".join(cand.children)
                    return True
            return False
        new, n = re.subn(pattern, token, cand.html, count=1)
        if n:
            cand.html = new
        return bool(n)

    def _heading_styles(self, items):
        """Heading levels from the PDF's own typography: headings set in the same
        size and font are one level, larger type ranks higher (marker's levels are
        often inconsistent: "Introduction" h4, the next section h2). Short one-line
        paragraphs set in a heading style become headings too (marker misses e.g.
        italic run-in heads)."""
        if self.an is None:
            return
        cache = {}

        def style(it):
            if id(it) not in cache:
                try:
                    cache[id(it)] = self.an.line_style(it.page, it.text)
                except Exception:
                    cache[id(it)] = None
            return cache[id(it)]

        heads = [it for it in items if it.kind == "heading"]
        known = [style(h) for h in heads if style(h)]
        if not heads or len(known) < 0.8 * len(heads):
            return
        body = Counter(st for st in (style(it) for it in items if it.kind == "para" and len(it.text) > 200) if st)
        body_style = body.most_common(1)[0][0] if body else None
        first_seen = {}
        for st in known:
            first_seen.setdefault(st, len(first_seen))
        classes = sorted(first_seen, key=lambda st: (-st[0], -st[2], first_seen[st]))
        rank = {st: i + 1 for i, st in enumerate(classes)}
        for h in heads:
            h.level = rank.get(style(h), len(classes) + 1)
        for it in items:
            if (it.kind == "para" and len(it.text) <= 100 and not re.search(r"[.,;:]$", it.text)
                    and style(it) in rank and style(it) != body_style):
                it.kind, it.level = "heading", rank[style(it)]
                self._count("headings_promoted")

    def _heading_levels(self, items):
        heads = [it for it in items if it.kind == "heading"]
        if not heads:
            return

        def kind_of(text):
            if re.match(r"^\d+\.\d+\.\d+\.?\s", text):
                return "n3"
            if re.match(r"^\d+\.\d+\.?\s", text):
                return "n2"
            if re.match(r"^(\d+\.?|[IVX]+\.)\s+\S", text):
                return "n1"
            if re.match(r"^\(\s*[a-z]\s*\)\s", text) or re.match(r"^[a-z]\)\s", text):
                return "alpha"
            if re.match(r"^\(\s*[ivx]+\s*\)\s", text):
                return "roman"
            if re.match(r"^[A-Z]\.\s+\S", text):
                return "Alpha"
            return None

        top = min(h.level for h in heads)
        # A label in smaller type above the title ("ARTICLE", "REVIEW ARTICLE",
        # "Research Paper") is not a heading: the title is the one heading in the
        # largest type that opens the first page, before the body text.
        body = next((i for i, it in enumerate(items) if it.kind == "para" and len(it.text) > 200), len(items))
        opening = [h for h in heads if h.page == heads[0].page and items.index(h) < body]
        tops = [h for h in opening if h.level == top]
        if heads[0].level != top and len(tops) == 1 and kind_of(tops[0].text) is None:
            for h in opening[:opening.index(tops[0])]:
                h.kind = "para"
                self._count("heading_labels_demoted")
            heads = [h for h in heads if h.kind == "heading"]
        kinds = [kind_of(h.text) for h in heads]
        first = heads[0]
        title_idx = None
        # A numbered chapter title ("1.2 The physicochemical properties of water")
        # is still the title when it is the only heading in the largest type and
        # opens the first page, before any body text.
        lead = items[:items.index(first)]
        sole_top = (first.page == min(it.page for it in items) and sum(h.level == top for h in heads) == 1
                    and len(heads) > 1 and not any(it.kind == "para" and len(it.text) > 200 for it in lead))
        if first.level == top and (kinds[0] is None or sole_top):
            title_idx = 0
            self.title = first.text
            kinds[0] = None                  # its number is not a section level
        numbered = [k for k in kinds if k]
        top_marker = min((h.level for h, k in zip(heads, kinds) if k == "n1"), default=2)
        distinct = sorted({h.level for i, h in enumerate(heads) if i != title_idx})
        stack = []
        fixed_depth = {"n1": 0, "n2": 1, "n3": 2}
        for i, (h, k) in enumerate(zip(heads, kinds)):
            if i == title_idx:
                h.level = 1
                continue
            if k:
                if k in stack:
                    del stack[stack.index(k) + 1:]
                elif k in fixed_depth:
                    stack = stack[:fixed_depth[k]] + [k]
                else:
                    stack.append(k)
                h.level = min(6, 1 + len(stack))
            elif numbered:
                if h.level <= top_marker:
                    stack = []
                    h.level = 2
                else:
                    h.level = min(6, 2 + len(stack))
            else:
                h.level = min(6, 2 + distinct.index(h.level))
        if self.title is None:
            self.title = first.text

    # ---- rendering

    def _ctx(self, page, heading=False):
        if self.an is None:
            return _Ctx(heading=heading, stats=self.stats)
        if page not in self._style_cache:
            try:
                phrases = self.an.styled_phrases(page)
            except Exception:
                phrases = {"italic": [], "bold": []}
            styles = {}
            for style in ("bold", "italic"):
                for ph in phrases.get(style, []):
                    styles[re.sub(r"\s+", " ", ph)] = style
            regex = None
            if styles:
                alts = sorted(styles, key=len, reverse=True)
                regex = re.compile(r"(?<!\w)(?:" + "|".join(r"\s+".join(map(re.escape, a.split(" ")))
                                                           for a in alts) + r")(?!\w)")
            self._style_cache[page] = (regex, styles)
        regex, styles = self._style_cache[page]
        return _Ctx(style_re=regex, styles=styles, heading=heading, stats=self.stats)

    def _save_image(self, item, rect, stem, dpi=FIGURE_DPI, max_px=FIGURE_MAX_PX):
        os.makedirs(os.path.join(self.out_dir, self.image_subdir), exist_ok=True)
        data = ext = None
        if self.an is not None:
            try:
                from pdfanalysis import encode_image
                img = self.an.render_region(item.page, rect, dpi=dpi, max_px=max_px, pad=0)
                if img is not None:
                    data, ext = encode_image(img)
            except Exception:
                data = None
        if data is None:
            for b64 in item.images.values():
                try:
                    data = base64.b64decode(b64)
                    ext = "png" if data[:4] == b"\x89PNG" else "jpg"
                    break
                except Exception:
                    continue
        if data is None:
            return None
        rel = f"{self.image_subdir}/{stem}.{ext}"
        with open(os.path.join(self.out_dir, rel), "wb") as f:
            f.write(data)
        return rel

    def _display_width(self, rel):
        """Width (percent) for a portrait image, so that its height stays within
        ~85% of a 3:4 e-reader screen even where readers ignore max-height in vh.
        None for images that already fit by width."""
        try:
            from PIL import Image
            with Image.open(os.path.join(self.out_dir, rel)) as im:
                w, h = im.size
        except Exception:
            return None
        aspect = h / w if w else 0
        return round(100 * PORTRAIT_FIT / aspect) if aspect > PORTRAIT_FIT else None

    def _caption_md(self, item):
        if item.caption is None:
            return ""
        return inline_md(item.caption.html, self._ctx(item.caption.page))

    def _render(self, it, in_box=False):
        ctx = self._ctx(it.page)
        if it.kind == "heading":
            hctx = self._ctx(it.page, heading=True)
            if _style_coverage(it.html, hctx)[0] >= 0.6:
                hctx = _Ctx(**{**hctx.__dict__, "no_italic": True})   # an italic heading style, not emphasis
            text = inline_md(it.html, hctx)
            text = re.sub(r"^\\?\(\s*([a-zA-Z]|[ivx]+|\d+)\s*\)", r"(\1)", text)
            if in_box:
                return f"**{text}**"
            return "#" * it.level + " " + text
        if it.kind == "equation" and it.drawn:
            md = self._render_equation_image(it)
            if md:
                return md
            it.drawn = False                    # no image: the formula as read
        if it.kind in ("para", "equation", "caption"):
            italic, bold = _style_coverage(it.html, ctx)
            if self.an is not None and len(it.text) >= 20:
                try:
                    from_pdf = self.an.block_styles(it.page, it.text)
                except Exception:
                    from_pdf = None
                if from_pdf:
                    italic, bold = max(italic, from_pdf[0]), max(bold, from_pdf[1])
            if italic >= 0.6 or bold >= 0.6:
                ctx = _Ctx(**{**ctx.__dict__, "no_italic": italic >= 0.6, "no_bold": bold >= 0.6})
                self._count("blocks_style_normalised")
            md = escape_line_start(inline_md(it.html, ctx))
            if italic >= 0.6 and md:
                md = f"[{md}]{{.italic}}"
            return md
        if it.kind == "footnote":   # left over when nothing could be anchored
            return "::: {.footnote-text}\n" + escape_line_start(inline_md(it.html, ctx)) + "\n:::"
        if it.kind == "quote":
            md = self._render(replace(it, kind="para"))
            return "\n".join("> " + line if line else ">" for line in md.split("\n"))
        if it.kind == "list":
            mds = [re.sub(r"^(?:[•●▪◦‣∙·–—]|\\-)\s*", "", inline_md(li, ctx)) for li in it.children]
            mds = [md for md in mds if md]
            numbering = _numbering([_unescape_md(md) for md in mds])
            if numbering:
                # The PDF's own numbers as a real ordered list ("- 1. text" would nest
                # a numbered list inside a bulleted one).
                kind, delim, values = numbering
                rest = [re.sub(r"^\\?\(?\s*\w{1,6}\s*\\?[.)]?\s+", "", md, count=1) for md in mds]
                it.numbering = (kind, delim, values[0], values[-1])
                return "\n".join(_list_marker(kind, delim, v) + " " + escape_line_start(r)
                                 for v, r in zip(values, rest))
            return "\n".join("- " + md for md in mds)
        if it.kind == "code":
            code = plain_text(parse_html(it.html)).strip("\n")
            fence = "~~~~" if "```" in code else "```"
            return f"{fence}\n{code}\n{fence}"
        if it.kind == "figure":
            self._fig_count += 1
            rel = self._save_image(it, self._figure_rect(it), f"p{it.page + 1}_fig{self._fig_count}")
            if rel is None:
                return self._caption_md(it)
            self.stats["figures"] = self.stats.get("figures", 0) + 1
            width = self._display_width(rel)
            # max-width, not width: together with the stylesheet's max-height it scales
            # proportionally; a fixed width plus a clamped height would distort the image.
            attrs = f"#fig{self._fig_count}" + (f' style="max-width:{width}%"' if width else "")
            return f"![{self._caption_md(it)}]({rel}){{{attrs}}}"
        if it.kind == "table":
            return self._render_table(it)
        if it.kind == "box":
            inner = "\n\n".join(self._with_notes(c, self._render(c, in_box=True)) for c in it.children)
            return "::: {.box}\n" + inner + "\n:::"
        return ""

    def _render_equation_image(self, it):
        """The equation as cropped from the PDF, at the size of the surrounding text."""
        self._fig_count += 1
        x0, y0, x1, y1 = it.bbox
        rel = self._save_image(it, (x0 - 0.004, y0 - 0.006, x1 + 0.004, y1 + 0.006),
                               f"p{it.page + 1}_eq{self._fig_count}")
        if rel is None:
            return None
        style = ""
        try:
            em = self.an.glyph_height(it.page)
            if em:
                width_pt = (x1 - x0 + 0.008) * self.an.page_size(it.page)[0]
                style = f' style="width:{width_pt / em:.1f}em"'
        except Exception:
            pass
        return f"![{md_escape(it.alt)}]({rel}){{.equation-image{style}}}"

    def _render_table(self, it):
        tree = parse_html(it.html)
        table = _find(tree, "table")
        parts = []
        cap = self._caption_md(it)
        if cap:
            parts.append(escape_line_start(cap))
        if table is not None:
            _fix_overspan(table)
        cols = _table_columns(table) if table is not None else 0
        wide = cols >= TABLE_IMAGE_MIN_COLS
        if table is None or wide or it.drawn:
            self._fig_count += 1
            x0, y0, x1, y1 = it.bbox
            rel = self._save_image(it, (x0 - 0.004, y0 - 0.004, x1 + 0.004, y1 + 0.004),
                                   f"p{it.page + 1}_table{self._fig_count}", TABLE_IMAGE_DPI, TABLE_IMAGE_MAX_PX)
            if rel:
                parts.append(f"![]({rel}){{.table-image}}")
        if table is not None and not it.drawn:
            cls = "table-wrap table-wide" if cols >= TABLE_WIDE_COLS else "table-wrap"
            parts.append(f"::: {{.{cls.replace(' ', ' .')}}}\n```{{=html}}\n{_unwrap_cells(safe_html(table))}\n```\n:::")
        if it.legend:
            ctx = self._ctx(it.page)
            # Notes set side by side in the PDF arrive as one line: "3) GABALLA ... 4) KÁLMÁN ..."
            lines = [line for h in it.legend
                     for line in re.split(r"\s+(?=\^?\d{1,2}\)\^?\s)", inline_md(h, ctx)) if line.strip()]
            lines = [re.sub(r"^(\^[^^\s]+\^)(?=\S)", r"\1 ", line) for line in lines]    # "^1)^ ULLMANN"
            if any(line.startswith("^") for line in lines):     # the split-off "4) KÁLMÁN" likewise
                lines = [re.sub(r"^(\d{1,2})\\?\)\s+", r"^\1)^ ", line) for line in lines]
            parts.append("::: {.table-notes}\n" + "\n\n".join(escape_line_start(line) for line in lines) + "\n:::")
        self.stats["tables"] = self.stats.get("tables", 0) + 1
        return "::: {.table-block}\n" + "\n\n".join(parts) + "\n:::"

    def _with_notes(self, it, md):
        if it.affiliations:
            ctx = self._ctx(it.page)
            block = "\n\n".join(escape_line_start(inline_md(h, ctx)) for h in it.affiliations)
            md += "\n\n::: {.affiliations}\n" + block + "\n:::"
        if not it.notes:
            return md
        defs = []
        for note_id, body, at_end in it.notes:
            if at_end:
                md += f"[^{note_id}]"
            defs.append(f"[^{note_id}]: " + inline_md(body, self._ctx(it.page)))
        return md + "\n\n" + "\n\n".join(defs)

    # ---- reference lists

    def _reference_entries(self, items):
        """One block per reference. At page and column breaks marker merges two
        entries into one item ("... Paul Limited. Rignot, E. & ...") or starts a new
        list with the tail of an entry. Numbered lists are split and joined at their
        labels; unnumbered ones at the PDF lines that start an entry, i.e. at the
        list's hanging (or first-line) indent."""
        out, section = [], None
        for it in items + [None]:
            if it is None or it.kind == "heading" or (section is not None and it.kind not in ("list", "para")):
                if section:
                    out.extend(self._reference_section(section))
                section = None
                if it is not None:
                    out.append(it)
                    if it.kind == "heading" and REFERENCE_HEADINGS.match(it.text):
                        section = []
                continue
            (section if section is not None else out).append(it)
        return out

    def _reference_section(self, sec):
        entries = [[it, h] for it in sec for h in (it.children if it.kind == "list" else [it.html])]
        if len(entries) < 3:
            return sec
        labels = [_REF_LABEL.match(html_plain(h)) for _, h in entries]
        if sum(1 for m in labels if m) >= 0.8 * len(entries):
            entries = self._split_numbered(entries)
        else:
            entries = self._split_by_indent(entries)
        if entries is None:
            return sec
        out = []
        for it in sec:
            mine = [h for owner, h in entries if owner is it]
            if not mine:
                continue
            if it.kind == "list":
                it.children = mine
                it.html = " ".join(mine)
                out.append(it)
            else:
                it.html = mine[0]
                out.append(it)
                out.extend(Item("para", it.page, it.bbox, h, it.btype) for h in mine[1:])
        return out

    def _split_numbered(self, entries):
        out = []
        labels = [_REF_LABEL.match(html_plain(h)) for _, h in entries]
        for idx, (owner, h) in enumerate(entries):
            m = labels[idx]
            before = labels[idx - 1] if idx else None
            after = labels[idx + 1] if idx + 1 < len(entries) else None
            if not m and out and before and after and int(after.group(1)) == int(before.group(1)) + 1:
                # 95. | <unnumbered> | 96.: the tail of 95 after a column break
                out[-1][1] = _join_blocks(out[-1][1], h)
                self._count("references_rejoined")
                continue
            expect = int(m.group(1)) + 1 if m else None
            while expect is not None:
                cut = None
                for x in re.finditer(r"[.)\]]((?:\s|</[^>]+>)+)(?:<[^/][^>]*>\s*)*\[?(\d{1,4})[.\])]\s", h):
                    if int(x.group(2)) == expect:
                        cut = x.end(1)         # after the period and any tags it closes
                        break
                if cut is None:
                    break
                first, h = _split_block(h, cut)
                out.append([owner, first])
                self._count("references_split")
                expect += 1
            out.append([owner, h])
        return out

    def _split_by_indent(self, entries):
        if self.an is None:
            return None
        # PDF lines of each list/paragraph, with their indent class within their column.
        lines_of = {}
        for owner in {id(o): o for o, _ in entries}.values():
            try:
                page_lines = self.an.text_lines(owner.page)
            except Exception:
                return None
            box = (owner.bbox[0] - 0.01, owner.bbox[1] - 0.005, owner.bbox[2] + 0.01, owner.bbox[3] + 0.005)
            ls = [(r, _match_key(t)) for r, n, t in page_lines if n >= 3 and _contained(r, box) >= 0.8]
            classed = []
            for r, key in ls:
                col = [r2 for r2, _ in ls
                       if min(r[2], r2[2]) - max(r[0], r2[0]) > 0.5 * min(r[2] - r[0], r2[2] - r2[0])]
                indent = r[0] - min(r2[0] for r2 in col)
                cls = "out" if indent < 0.006 else "in" if indent < 0.08 else None
                if cls and len(key) >= 12:
                    classed.append((cls, key[:25]))
            lines_of[id(owner)] = classed

        def first_line_class(owner, h):
            key = _match_key(html_plain(h))
            hits = [c for c, k in lines_of[id(owner)] if key.startswith(k)]
            return hits[0] if len(hits) == 1 else None

        votes = Counter(first_line_class(o, h) for o, h in entries)
        votes.pop(None, None)
        if not votes:
            return None
        start, n = votes.most_common(1)[0]
        if n < 3 or n < 0.75 * sum(votes.values()):
            return None
        if not any(c != start for ls in lines_of.values() for c, _ in ls):
            return None                    # no indent to tell entries apart
        heads = {_match_key(html_plain(h)) for _, h in entries}
        out = []
        for owner, h in entries:
            if out and first_line_class(owner, h) not in (start, None):
                out[-1][1] = _join_blocks(out[-1][1], h)
                self._count("references_rejoined")
                continue
            # Entry-start lines that no entry starts with: two entries merged there.
            starts = [k for c, k in lines_of[id(owner)] if c == start and not any(x.startswith(k) for x in heads)]
            while True:
                key, offsets = _text_offsets(h)
                cuts = [key.find(k) for k in starts if key.count(k) == 1 and key.find(k) > 0]
                if not cuts:
                    break
                first, h = _split_block(h, offsets[min(cuts)])
                out.append([owner, first])
                self._count("references_split")
            out.append([owner, h])
        return out

    # ---- paragraph continuation

    @staticmethod
    def _ends_open(md):
        tail = NOTE_TOKEN.sub("", md)
        tail = re.sub(r"\[\^[^\]]+\]$", "", tail).rstrip(" *_^~")
        if not tail:
            return False
        if tail.endswith("-") and len(tail) > 1 and tail[-2].isalpha():
            return True
        if re.search(r"[.!?:;…][\"'”’)\]]*$", tail):
            return False
        return True

    @staticmethod
    def _starts_continuation(md, prev_md):
        head = md.lstrip("*_ ")
        if not head:
            return False
        if head[0].islower() or head[0] in ",;)]":
            return True
        # "... abrupt changes in climate" | "(Alley et al. 2003). The changes ...": a
        # parenthesis after a sentence cut off mid-way, unless it enumerates ("(a) ...").
        if (head[0] == "(" and not re.match(r"\((?:[a-z]|[ivx]+|\d{1,2})\s?\)", head, re.I)
                and not re.fullmatch(r"\(.*\)", head.strip(), re.S)          # an aside of its own
                and re.search(r"[a-zà-ÿ]$", NOTE_TOKEN.sub("", prev_md).rstrip(" *_"))):
            return True
        # "... published by the | Royal Society": only when the paragraph really ends
        # on a function word, and only for real paragraphs (not title/byline lines).
        tail = NOTE_TOKEN.sub("", prev_md).rstrip(" *_")
        last = re.search(r"(?<![\w.])([A-Za-zÀ-ÿ]+)$", tail)
        return bool(last) and last.group(1).lower() in CONTINUATION_WORDS and len(tail) >= 80

    # ---- marker output that can't be trusted

    def _unreliable_markup(self, items):
        """Shredded tables are shown as the picture from the PDF only. On pages set
        sideways marker's sub/superscripts are guesses from unrotated positions ("with
        <sup>a</sup> time lag"): dropped, _scripts restores the real ones from the PDF."""
        for it in items:
            if it.kind == "table":
                if not it.drawn and _shredded_table(it.html):
                    it.drawn = True
                    self._count("tables_as_images")
                continue
            try:
                rotated = self.an is not None and self.an.rotation(it.page)
            except Exception:
                rotated = False
            if not rotated or it.kind not in ("para", "heading", "list", "caption", "footnote"):
                continue
            strip = lambda h: re.sub(r"</?su[bp]>", "", h)
            it.html = strip(it.html)
            it.children = [strip(c) if isinstance(c, str) else c for c in it.children]

    # ---- lists

    def _page_body(self, page):
        """-> (lines, body lines, body height) of a page's text layer (page fractions);
        body lines are the wide lines in the dominant size."""
        cache = self.__dict__.setdefault("_page_body_cache", {})
        if page not in cache:
            cache[page] = None
            try:
                lines = self.an.text_lines(page)
            except Exception:
                lines = []
            wide = [fr for fr, n, _ in lines if n >= 20 and fr[2] - fr[0] >= 0.25 and fr[2] - fr[0] > fr[3] - fr[1]]
            if len(wide) >= 3:
                body_h = statistics.median_low(fr[3] - fr[1] for fr in wide)
                body = [fr for fr in wide if abs((fr[3] - fr[1]) - body_h) <= 0.08 * body_h]
                cache[page] = (lines, body, body_h)
        return cache[page]

    def _labelled_lines(self, page):
        """Body line boxes of a page whose text opens with a list label or bullet."""
        metrics = self._page_body(page)
        if metrics is None:
            return set()
        body = set(metrics[1])
        return {fr for fr, _, t in metrics[0] if fr in body and _LINE_LABEL.match(t)}

    def _column_lefts(self, parity):
        """Left edges of the body text columns on odd or even pages (books mirror their
        margins): the leftmost edge many lines start at, and any further one a column
        width to its right. Pooled over the document, because a page that is all
        bullet points has no line at the margin to measure."""
        cache = self.__dict__.setdefault("_column_left_cache", {})
        if parity not in cache:
            pages = list(range(parity, len(self.an), 2))
            if len(pages) > 30:
                pages = [pages[int(i * len(pages) / 30)] for i in range(30)]
            # Lines opening with a label ("C.1.3", "2.1", "a)") or a bullet may hang
            # left of the text column: they do not mark its edge.
            starts = sorted((fr[0], p) for p in pages for fr in (self._page_body(p) or ((), (), 0))[1]
                            if fr not in self._labelled_lines(p))
            clusters = []
            for x, p in starts:
                if clusters and x - clusters[-1][-1][0] <= 0.006:
                    clusters[-1].append((x, p))
                else:
                    clusters.append([(x, p)])
            # A margin recurs on many pages; a few pages set differently (wide tables,
            # a title page) do not move it.
            n_pages = len({p for _, p in starts})
            cols = []
            for c in clusters:
                x = statistics.median(v for v, _ in c)
                if (len(c) >= max(3, 0.05 * len(starts)) and len({p for _, p in c}) >= max(1, 0.3 * n_pages)
                        and (not cols or x - cols[-1] >= 0.25)):
                    cols.append(x)
            cache[parity] = cols
        return cache[parity]

    def _body_lines(self, page):
        """-> (lines, body_lefts, body_height) of a page's text layer (page fractions).
        body_lefts: where body text starts, one edge per column."""
        metrics = self._page_body(page)
        if metrics is None:
            return None
        lines, body, body_h = metrics
        cols = self._column_lefts(page % 2)
        # A page set differently (a wider title page, a landscape spread): its own lines.
        outside = sum(fr[0] < cols[0] - 0.01 for fr in body) if cols else 0
        if not cols or outside >= max(2, 0.2 * len(body)):
            cols = [statistics.median(fr[0] for fr in body)]
        # Labels hanging in the margin ("C.1.3" with the text indented after it): the
        # text column is where the unlabelled lines start.
        labelled = self._labelled_lines(page)
        plain = [fr for fr in body if fr not in labelled]

        def at_margin(fr):
            return any(abs(fr[0] - c) <= 0.008 for c in cols)

        if len(plain) >= 3 and any(at_margin(fr) for fr in labelled) and not any(at_margin(fr) for fr in plain):
            cols = [statistics.median(fr[0] for fr in plain)]
        return lines, cols, body_h

    def _li_parts(self, page, li, box, in_refs=False):
        """-> [(kind, html)] for one list item marker found: kind "li" (a real item),
        "para" (body text marker took for an item) or "quote" (an indented passage in
        smaller type, such as numbered points quoted as one paragraph)."""
        text = html_plain(li).strip()
        metrics = self._body_lines(page) if self.an is not None and not in_refs else None
        if metrics is None:
            return [("para" if _run_in(text) else "li", li)]
        lines, body_lefts, body_h = metrics
        x0, y0, x1, y1 = box
        # Lines at least half inside the item's box: marker's boxes run a little into
        # the next item's first line, or stop a little short of their own.
        mine = [(fr, t) for fr, n, t in lines if t.strip()
                and x0 - 0.01 <= (fr[0] + fr[2]) / 2 <= x1 + 0.01
                and min(fr[3], y1 + 0.002) - max(fr[1], y0 - 0.002) >= 0.5 * (fr[3] - fr[1])]
        if not mine:
            return [("para" if _run_in(text) else "li", li)]

        def small(fr):
            return (fr[3] - fr[1]) < 0.92 * body_h

        def flush(fr):
            return any(abs(fr[0] - left) <= 0.008 for left in body_lefts)

        if "<math" in li:
            return [("li", li)]
        if _run_in(text):
            return [("quote" if all(small(fr) and not flush(fr) for fr, _ in mine) else "para", li)]
        first = mine[0][1].lstrip()
        # Some fonts map their bullet to "." in the text layer (". What are ...").
        bullet = first[:1] in BULLETS or re.match(r"\.\s", first)
        body = [fr for fr, _ in mine if not small(fr)]
        if (_enumerator(text) or bullet or len(body) < 2 or small(mine[0][0])
                or not all(flush(fr) for fr in body)):
            return [("li", li)]

        # Body text: flush with the text column at body size. Lines in smaller type
        # further in are a quotation marker merged into it.
        runs = []
        for fr, t in mine:
            kind = "quote" if small(fr) and not flush(fr) else "para"
            if not runs or runs[-1][0] != kind:
                runs.append((kind, t))
        key = [c.lower() for c in text if c.isalnum()]
        nonspace = [i for i, c in enumerate(c for c in text if not c.isspace()) if c.isalnum()]
        parts, done = [], 0
        for (kind, _), (_, start) in zip(runs, runs[1:] + [(None, None)]):
            if start is None:
                parts.append([kind, li])
                break
            probe = [c.lower() for c in fix_text(start) if c.isalnum()][:15]
            at = next((i for i in range(done, len(key) - len(probe) + 1) if key[i:i + len(probe)] == probe), None)
            if len(probe) < 6 or at is None:
                parts.append([kind, li])        # can't place the boundary: keep the rest together
                break
            head, li = _split_html(li, nonspace[at] - (nonspace[done] if done else 0))
            parts.append([kind, head])
            done = at
        # "– but also offers ...": marker took the dash opening the paragraph for a bullet.
        if first[:1] in "–—" and not text.startswith(first[:1]) and parts and parts[0][0] == "para":
            parts[0][1] = first[0] + " " + parts[0][1]
        return [(k, h) for k, h in parts if html_plain(h).strip()]

    def _lists(self, items):
        """Splits marker's list groups into what the PDF shows: real items stay a list;
        body text and quotations swept into a group become paragraphs and quotes."""
        out, in_refs = [], False
        for it in items:
            if it.kind == "heading":
                in_refs = bool(REFERENCE_HEADINGS.match(it.text))
            if it.kind != "list":
                out.append(it)
                continue
            lis, boxes = [], []

            def flush():
                if lis:
                    box = boxes[0]
                    for b in boxes[1:]:
                        box = _union(box, b)
                    out.append(Item("list", it.page, box, " ".join(lis), it.btype, children=list(lis), boxes=list(boxes)))
                    lis.clear()
                    boxes.clear()

            boxes_in = it.boxes if len(it.boxes) == len(it.children) else [it.bbox] * len(it.children)
            for li, box in zip(it.children, boxes_in):
                # A bullet read as a full stop: ". What results have been achieved ..."
                li = re.sub(r"^(\s*(?:<[^>]+>\s*)*)\.\s+(?=\S)", r"\1", li)
                for kind, part in self._li_parts(it.page, li, box, in_refs):
                    if kind == "li":
                        lis.append(part)
                        boxes.append(box)
                    else:
                        flush()
                        out.append(Item(kind, it.page, box, part, "ListItem"))
                        self._count("list_items_not_a_list")
            flush()
            if it.notes and out:
                out[-1].notes = list(it.notes)
        return out

    def _merge_continuations(self, blocks):
        """blocks: list of [item, md]. Joins paragraphs split by page/column breaks or
        floats (figures, tables, boxes); the floats end up after the joined paragraph."""
        out = []
        open_idx = None
        open_page = None          # page of the open paragraph's last piece
        open_list = None          # index of the last numbered list, while only floats follow it
        for blk in blocks:
            it, md = blk
            if it.kind == "list" and it.numbering and open_list is not None:
                prev_it, prev_md = out[open_list]
                k, d, first, last = prev_it.numbering
                if (k, d) == it.numbering[:2] and it.numbering[2] == last + 1 and it.page - prev_it.page <= 1:
                    # Notes 1-11 on one page, 12-15 on the next: one list, not two.
                    prev_it.numbering = (k, d, first, it.numbering[3])
                    prev_it.notes.extend(it.notes)
                    out[open_list] = [prev_it, prev_md + "\n" + md]
                    prev_it.page = it.page
                    continue
            if it.kind == "list" and it.numbering:
                open_list = len(out)
            elif it.kind not in ("figure", "table", "box", "caption", "footnote"):
                open_list = None
            if (it.kind == "para" and open_idx is not None and len(md) < 300
                    and re.fullmatch(r"\(.*\)", md.strip(), re.S) and not self._starts_continuation(md, out[open_idx][1])):
                # "(The positive ions X+ are called cations ...)" set beside an equation:
                # an aside, not the end of the paragraph it interrupts.
                out.append(blk)
                continue
            if it.kind == "para" and open_idx is not None:
                prev_it, prev_md = out[open_idx]
                drop_cap = re.fullmatch(r"\**[A-ZÀ-Þ]\**", prev_md) and md[:1].islower()
                if (drop_cap or self._starts_continuation(md, prev_md)) and it.page - open_page <= 1:
                    if drop_cap:
                        joined = prev_md.strip("*") + md
                    elif prev_md.endswith("-") and md[:1].islower():
                        joined = prev_md[:-1] + md
                    else:
                        joined = prev_md + " " + md
                    prev_it.notes.extend(it.notes)
                    out[open_idx] = [prev_it, joined]
                    open_page = it.page
                    self.stats["paragraphs_rejoined"] = self.stats.get("paragraphs_rejoined", 0) + 1
                    if not self._ends_open(joined):
                        open_idx = None
                    continue
            out.append(blk)
            if it.kind == "para":
                open_idx = len(out) - 1 if self._ends_open(md) else None
                open_page = it.page
            elif it.kind not in ("figure", "table", "box", "caption", "footnote"):
                open_idx = None
        return out

    # ---- main

    def convert(self):
        items = self._collect()
        sample = " ".join(it.text for it in items)
        mathpi = len(_MATHPI_PAIR.findall(sample)) >= 2
        token = _MATHPI.set(mathpi)
        try:
            return self._convert(items)
        finally:
            _MATHPI.reset(token)

    def _convert(self, items):
        items = self._drop_noise(items)
        self._unreliable_markup(items)
        self._ligature_fix(items)
        self._text_layer_fix(items)
        self._table_text_fix(items)
        self._math_fix(items)
        self._scripts(items)
        items = self._lists(items)
        items = self._drop_caps(items)
        items = self._figures_and_captions(items)
        items = self._drop_figure_labels(items)
        items = self._drop_decorations(items)
        items = self._boxes(items)
        items = self._page_notes(items)
        items = self._footnotes(items)
        self._index_texts(items)
        self._heading_styles(items)
        self._heading_levels(items)
        # Journal lines etc. printed above the title would otherwise become a
        # chapter of their own (pandoc splits at headings): move them below it.
        title_pos = next((i for i, it in enumerate(items) if it.kind == "heading" and it.level == 1), None)
        if title_pos:
            items = [items[title_pos]] + items[:title_pos] + items[title_pos + 1:]
        items = self._reference_entries(items)

        blocks = []
        for it in items:
            md = self._render(it)
            if md.strip():
                blocks.append([it, md])
        blocks = self._merge_continuations(blocks)

        out, in_refs, ref_open = [], False, False
        for it, md in blocks:
            if it.kind == "heading":
                if in_refs:
                    out.append(":::")
                    in_refs = False
                out.append(self._with_notes(it, md))
                if REFERENCE_HEADINGS.match(it.text):
                    out.append("::: {.references}")
                    in_refs = True
                continue
            if in_refs and it.kind in ("list", "para") and not it.notes:
                entries = ([escape_line_start(line[2:] if line.startswith("- ") else line) for line in md.split("\n")]
                           if it.kind == "list" else [md])
                for entry in entries:
                    head = _unescape_md(entry).lstrip("*_[")
                    if ref_open and (head[:1].islower() or _unescape_md(out[-1]).endswith(("/", "-"))):
                        # "... the science of" | "hydrology. Water Resources ..." (column break)
                        out[-1] += ("" if out[-1].endswith(("/", "-")) else " ") + entry
                        self._count("references_rejoined")
                    else:
                        out.append(entry)
                    ref_open = not re.search(r"[.)\]]\**$", _unescape_md(out[-1]).rstrip())
                continue
            ref_open = False
            out.append(self._with_notes(it, md))
        if in_refs:
            out.append(":::")
        return "\n\n".join(out).strip() + "\n"


def convert(doc, analyzer=None, out_dir=".", drop_cover=True):
    """Returns (markdown, title, stats)."""
    conv = Converter(doc, analyzer, out_dir, drop_cover=drop_cover)
    md = conv.convert()
    return md, conv.title, conv.stats
