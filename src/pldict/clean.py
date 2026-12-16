"""Cleaning raw text.

Only scraping artifacts are removed, texts stays as is in terms
of punctuation, capitalization, etc.
"""

import html
import re
import unicodedata
from functools import reduce
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

type Step = Callable[[str], str]

# subtitle have some weird tags that are not really valid text.
_SUBTITLE_TAG = re.compile(r"\{(?:\\|[a-z]:)[^{}\n]*\}", re.IGNORECASE)

# Known tag names only, so that a typed <3 or <lol> would survive.
# SpeakLeash replaced links with <<URL>>, also inside attributes.
_ATTRS = r"(?:\s(?:<<URL>>|[^<>])*)?/?>"
_INLINE_TAG = re.compile(
    rf"</?(?:a|b|i|u|s|em|strong|span|font|small|sub|sup|img){_ATTRS}",
    re.IGNORECASE,
)
_BLOCK_TAG = re.compile(
    r"</?(?:br|p|div|ul|ol|li|table|thead|tbody|tr|td|th|hr|h[1-6]|blockquote"
    rf"|center|html|head|title|body){_ATTRS}",
    re.IGNORECASE,
)
_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)

_INVISIBLE = re.compile(
    "["
    "\N{SOFT HYPHEN}"
    "\N{ZERO WIDTH SPACE}"
    "\N{ZERO WIDTH NON-JOINER}"
    "\N{LEFT-TO-RIGHT MARK}"
    "\N{RIGHT-TO-LEFT MARK}"
    "\N{WORD JOINER}"
    "\N{ZERO WIDTH NO-BREAK SPACE}"
    "]",
)


def strip_subtitle_tags(text: str) -> str:
    """Remove subtitle formatting such as `{c:$8FBC8F}`."""
    return _SUBTITLE_TAG.sub("", text)


def strip_html_tags(text: str) -> str:
    """Remove HTML tags. The ones that end a block become line breaks."""
    return _BLOCK_TAG.sub("\n", _INLINE_TAG.sub("", text))


def unescape_entities(text: str) -> str:
    """Turn `&amp;` into `&`. Runs after the tags, so `&lt;b&gt;` stays text."""
    return _ENTITY.sub(lambda m: html.unescape(m[0]), text)


def fix_unicode(text: str) -> str:
    """To NFC and remove invisible characters."""
    return unicodedata.normalize("NFC", _INVISIBLE.sub("", text))


def squeeze_whitespace(text: str) -> str:
    """Collapse whitespace within lines and drop empty lines."""
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


RECIPE: tuple[Step, ...] = (
    strip_subtitle_tags,
    strip_html_tags,
    unescape_entities,
    fix_unicode,
    squeeze_whitespace,
)


def clean(text: str, recipe: tuple[Step, ...] = RECIPE) -> str:
    """Run the steps of a recipe in order.

    Args:
        text: Raw text of one document.
        recipe: Steps to run, first to last.

    Returns:
        The cleaned text; empty if nothing is left.
    """
    return reduce(lambda acc, step: step(acc), recipe, text)
