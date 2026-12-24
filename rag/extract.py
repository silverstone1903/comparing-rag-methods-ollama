"""PDF'ten sayfa sayfa metin çıkarma."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

# Eski Türkçe yazı tipleri bu harfleri yanlış kodlarla saklar.
_TR_FIX = str.maketrans(
    {"›": "ı", "‹": "İ", "¤": "ğ", "⁄": "Ğ", "ﬂ": "ş", "ﬁ": "Ş"}
)
# Satır sonunda bölünmüş sözcük: "direk-\nsiyon" -> "direksiyon"
_HYPHEN_BREAK = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-zçğıöşü])")


def _has_broken_turkish(text: str) -> bool:
    """Yazı tipi hatasını tanır: "›" harflerin arasında geçiyor ve hiç "ı" yok.

    Dönüşüm yalnızca bu belgelere uygulanır; başka PDF'lerde "ﬁ" gerçek bir
    bitişik harf, "‹ ›" ise tırnak olabilir.
    """
    inside_words = len(re.findall(r"[^\W\d_]›|›[^\W\d_]", text))
    return inside_words > 50 and inside_words > 10 * text.count("ı")


def clean(text: str) -> str:
    text = _HYPHEN_BREAK.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(path: Path) -> list[str]:
    """Sayfa metinlerini döndürür. Boş sayfalar "" olarak kalır, okuma durmaz."""
    with pymupdf.open(path) as doc:
        raw = [page.get_text() for page in doc]
    if _has_broken_turkish("".join(raw)):
        raw = [text.translate(_TR_FIX) for text in raw]
    return [clean(text) for text in raw]
