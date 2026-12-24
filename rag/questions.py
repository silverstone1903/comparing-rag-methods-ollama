"""Soru seti ve bulunan kaynakların kanıtla karşılaştırılması."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

from .config import Corpus
from .index import Document

QUOTE_COVERAGE = 0.6  # alıntının en az bu kadarı modele giden metinde olmalı
_NUMBER = re.compile(r"\d+")
# Bu durumdaki sorular hiçbir testte ve özette kullanılmaz.
EXCLUDED = {"ret", "düzeltilecek", "değişmiş"}

TYPE_LABELS = {
    "tek_bilgi": "Single fact",
    "adimlar": "Step by step",
    "aciklama": "Explanation",
    "farkli_ifade": "Reworded",
    "tablo_sayi": "Table or number",
    "cok_bolumlu": "Multi-section",
    "cevapsiz": "Unanswerable",
    "kisa": "Short lookup",
}


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str
    type: str
    answerable: bool
    doc: str
    groups: list[list[int]]  # her gruptan en az bir sayfa gerekir
    quotes: dict[int, list[str]]
    key_facts: list[str]  # doğru cevapta bulunması gereken bilgiler
    review: str  # "onaylı" | "gerekmez" | "bekliyor" | EXCLUDED içindekiler


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    """İlk sayfayı başlık satırına göre okur. Ek paket gerektirmemesi için
    dosyanın içindeki XML doğrudan okunur; yalnızca metin hücreleri beklenir."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def text_of(node) -> str:
        # Biçimlendirilmiş metin birden çok parçaya bölünebilir; fonetik ekler atlanır.
        parts = node.findall(f"{ns}t") + node.findall(f"{ns}r/{ns}t")
        return "".join(t.text or "" for t in parts)

    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [text_of(si) for si in root.findall(f"{ns}si")]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in sheet.iter(f"{ns}row"):
        cells = {}
        for c in row.findall(f"{ns}c"):
            column = "".join(ch for ch in c.get("r", "") if ch.isalpha())
            if c.get("t") == "inlineStr":
                node = c.find(f"{ns}is")
                cells[column] = text_of(node) if node is not None else ""
            else:
                value = c.findtext(f"{ns}v") or ""
                cells[column] = shared[int(value)] if c.get("t") == "s" and value else value
        rows.append(cells)
    if not rows:
        return []
    header = {column: name.strip() for column, name in rows[0].items()}
    return [
        {name: cells.get(column, "") for column, name in header.items()} for cells in rows[1:]
    ]


def _reviews(path: Path) -> dict[str, dict]:
    """Kontrol dosyasının satırları (soru id'sine göre)."""
    if not path.exists():
        return {}
    rows = _read_xlsx(path)
    return {row["id"].strip(): row for row in rows if row.get("id", "").strip()}


def _review_state(q: dict, row: dict | None) -> str:
    """Kontrol dosyasındaki karar.

    "düzeltilecek": yazılan düzeltme soru dosyasına işlenmemiş. İşlenince sorunun
    `applied_correction` alanına aynı metin yazılır ve onay geçerli olur.
    "değişmiş": soru veya cevap hücresi doğrudan değiştirilmiş.
    """
    if row is None:
        return "bekliyor"
    mark = (row.get("onay (E/H)") or "").strip().upper()[:1]
    if mark == "H":
        return "ret"
    correction = (row.get("düzeltme") or "").strip()
    if correction:
        if correction != (q.get("applied_correction") or "").strip():
            return "düzeltilecek"
    else:
        for column, key in (("soru", "question"), ("cevap", "answer")):
            cell = " ".join((row.get(column) or "").split())
            # "+" ile başlayan metni Excel formül sanıp "#AD?" yazabilir.
            if cell != " ".join(q[key].split()) and not cell.startswith("#"):
                return "değişmiş"
    return "onaylı" if mark == "E" else "bekliyor"


def load_questions(corpus: Corpus) -> list[Question]:
    reviews = _reviews(corpus.review)
    out = []
    with open(corpus.questions, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            quotes: dict[int, list[str]] = {}
            for e in q["evidence"]:
                quotes.setdefault(e["page"], []).append(e["quote"])
            review = _review_state(q, reviews.get(q["id"]))
            if review == "bekliyor" and not corpus.review_required:
                review = "gerekmez"
            out.append(
                Question(
                    id=q["id"],
                    question=q["question"],
                    answer=q["answer"],
                    type=q.get("type") or ("kisa" if q["answerable"] else "cevapsiz"),
                    answerable=q["answerable"],
                    doc=q["doc_id"],
                    groups=q["evidence_groups"],
                    quotes=quotes,
                    key_facts=q.get("key_facts") or [],
                    review=review,
                )
            )
    return out


@lru_cache(maxsize=64)
def _normalized(text: str) -> tuple[str, list[int]]:
    """Yalnızca harf ve rakamlar, her birinin özgün metindeki konumuyla."""
    chars, positions = [], []
    for i, ch in enumerate(text):
        for c in ch.lower():
            if c.isalnum():
                chars.append(c)
                positions.append(i)
    return "".join(chars), positions


@lru_cache(maxsize=2048)
def _occurrences(text: str, quote: str) -> list[list[int]]:
    """Alıntının belgede geçtiği yerler (karakter konumları olarak)."""
    norm, positions = _normalized(text)
    needle = "".join(c for ch in quote for c in ch.lower() if c.isalnum())
    out, at = [], norm.find(needle) if needle else -1
    while at != -1:
        out.append(positions[at : at + len(needle)])
        at = norm.find(needle, at + 1)
    return out


def _quote_present(text: str, quote: str, answer: str, spans: list[tuple[int, int]]) -> bool:
    """Alıntının en az bir geçişi, seçilen aralıkların içinde mi?

    Parça sınırı alıntının önemsiz bir ucunu dışarıda bırakabilir; bu yüzden
    tamamı aranmaz. Cevapta da geçen sayılar ise mutlaka içeride olmalıdır.
    """
    needed = set(_NUMBER.findall(answer)) & set(_NUMBER.findall(quote))
    for places in _occurrences(text, quote):
        inside = {i for i in places if any(start <= i < end for start, end in spans)}
        if len(inside) < QUOTE_COVERAGE * len(set(places)):
            continue
        visible = "".join(
            text[i] if i in inside else " " for i in range(places[0], places[-1] + 1)
        )
        if needed <= set(_NUMBER.findall(visible)):
            return True
    return False


def score_sources(question: Question, sources: list, docs: list[Document]) -> dict | None:
    """Kanıt ölçümleri. Cevabı belgede olmayan sorularda None döner.

    Kanıt cümlesinin belgedeki yeri bilindiği için benzerliğe değil, o yerin
    modele giden metinde olup olmadığına bakılır. Böylece yan yana iki parçaya
    bölünen cümle bulunmuş, yalnızca benzeyen başka bir cümle bulunmamış sayılır.

    recall: bulunan kanıt gruplarının oranı, complete: hepsi bulundu mu,
    rr: ilk kanıtın tamamlandığı sıranın tersi (MRR için).
    """
    if not question.groups:
        return None
    text = next((d.text for d in docs if d.name == question.doc), None)
    if text is None:
        return None

    spans = []  # soru belgesinden gelen aralıklar; diğer belgeler sırayı korur
    for s in sources:
        start, end = s.start, s.end
        if s.doc == question.doc and not end:  # konumu kaydedilmemiş eski sonuç
            start = text.find(s.text)
            end = start + len(s.text) if start >= 0 else 0
        spans.append((start, end) if s.doc == question.doc and end else (0, 0))

    def found(group: list[int], count: int) -> bool:
        # Gruptaki sayfalar birbirinin yerine geçer; bir sayfadaki alıntılar
        # ise cevabı birlikte oluşturur.
        return any(
            question.quotes.get(page)
            and all(
                _quote_present(text, q, question.answer, spans[:count])
                for q in question.quotes[page]
            )
            for page in group
        )

    hits = sum(found(g, len(spans)) for g in question.groups)
    first = next(
        (k for k in range(1, len(spans) + 1) if any(found(g, k) for g in question.groups)),
        None,
    ) if hits else None
    return {
        "recall": hits / len(question.groups),
        "complete": hits == len(question.groups),
        "rr": 1 / first if first else 0.0,
    }
