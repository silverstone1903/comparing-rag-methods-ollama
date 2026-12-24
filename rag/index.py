"""Parçalama, Chroma (embedding) ve BM25 indeksleri.

Belge metni ve parçalar `.chroma_v7/<koleksiyon>.json` içinde, vektörler
Chroma'da durur. Koleksiyon adı ayarların özetini taşır: bir ayar değişince
yeni koleksiyon oluşur, eskisi silinmez.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import chromadb
import ollama
import pymupdf
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from . import config
from .config import Corpus
from .extract import extract_pages

INDEX_VERSION = 1  # çıkarma veya parçalama kodu değişince artırılır
_TOKEN = re.compile(r"\w+")


class IndexNotReady(RuntimeError):
    """İndeks hiç oluşturulmamış veya yarım kalmış."""


class DocumentMissing(IndexNotReady):
    """İndekslenecek belge yerinde değil."""


@dataclass
class Document:
    name: str
    text: str
    page_starts: list[int]  # her sayfanın `text` içindeki başlangıcı

    def pages(self, start: int, end: int) -> list[int]:
        """Verilen aralığın geçtiği sayfalar (1'den başlar)."""
        first = bisect.bisect_right(self.page_starts, start)
        last = bisect.bisect_right(self.page_starts, max(start, end - 1))
        return list(range(first, last + 1))


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: int
    start: int
    end: int


def build_document(name: str, pages: list[str]) -> Document:
    starts, parts, pos = [], [], 0
    for text in pages:
        starts.append(pos)
        parts.append(text)
        pos += len(text) + 1
    return Document(name, "\n".join(parts), starts)


def split(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Metni sözcük ortasından kesmeden, örtüşen aralıklara böler."""
    spans: list[tuple[int, int]] = []
    start, n = 0, len(text)
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind(" ", start + 1, end + 1), text.rfind("\n", start + 1, end + 1))
            if cut > start + overlap:
                end = cut
        spans.append((start, end))
        if end >= n:
            break
        nxt = end - overlap
        while nxt < end and not text[nxt - 1].isspace():
            nxt += 1
        start = max(nxt, start + 1)
    return spans


def tokenize(text: str, lang: str) -> list[str]:
    """BM25 sözcükleri. Türkçede ilk 5 harf, kök yerine kullanılır."""
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    tokens = _TOKEN.findall(text.lower())
    if lang == "tr":
        return [t if any(c.isdigit() for c in t) else t[:5] for t in tokens]
    return tokens


def embed(texts: list[str], prefix: str) -> list[list[float]]:
    out = ollama.embed(
        model=config.EMBED_MODEL,
        input=[prefix + t for t in texts],
        keep_alive=config.KEEP_ALIVE,
    )
    return [list(v) for v in out.embeddings]


@lru_cache(maxsize=256)
def _file_digest(path: Path, size: int, mtime_ns: int) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(corpus: Corpus) -> str:
    """İndeksi belirleyen her şeyin özeti: ayarlar, belgeler, metin çıkarıcı."""
    h = hashlib.sha256()
    settings = [
        INDEX_VERSION,
        pymupdf.__version__,
        config.EMBED_MODEL,
        config.EMBED_DOC_PREFIX,
        config.CHUNK_CHARS,
        config.CHUNK_OVERLAP,
    ]
    h.update(json.dumps(settings).encode())
    for path in corpus.files:
        if not path.exists():
            raise DocumentMissing(str(path))
        st = path.stat()
        digest = _file_digest(path, st.st_size, st.st_mtime_ns)
        h.update(f"{path.name}:{digest}".encode())
    return h.hexdigest()[:8]


def build_bm25(tokens: list[list[str]]) -> BM25Okapi:
    """BM25; sözcük yaygınlaştıkça ağırlığı hep azalan IDF ile.

    rank_bm25, parçaların yarısından çoğunda geçen sözcüklere ("ve", "bir",
    "jazz") sabit bir taban ağırlık verir; bu, daha seyrek ve ayırt edici
    birçok sözcüğün ağırlığından yüksektir. Burada Lucene'in formülü kullanılır.
    """
    bm25 = BM25Okapi(tokens)
    frequency: dict[str, int] = {}
    for words in tokens:
        for word in set(words):
            frequency[word] = frequency.get(word, 0) + 1
    n = len(tokens)
    bm25.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
    return bm25


_client_lock = threading.Lock()
_client = None


def get_client():
    global _client
    with _client_lock:
        if _client is None:
            config.STORE_DIR.mkdir(exist_ok=True)
            _client = chromadb.PersistentClient(
                path=str(config.STORE_DIR / "chroma"),
                settings=Settings(anonymized_telemetry=False),
            )
        return _client


@dataclass
class Index:
    corpus: Corpus
    docs: list[Document]
    chunks: list[Chunk]
    collection: object
    bm25: BM25Okapi
    by_id: dict[str, Chunk] = field(default_factory=dict)

    def text(self, chunk: Chunk) -> str:
        return self.docs[chunk.doc].text[chunk.start : chunk.end]

    def dense(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        vector = embed([query], config.EMBED_QUERY_PREFIX)
        res = self.collection.query(
            query_embeddings=vector, n_results=k, include=["distances"]
        )
        return [
            (self.by_id[i], 1 - float(d))
            for i, d in zip(res["ids"][0], res["distances"][0])
        ]

    def lexical(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query, self.corpus.lang))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


def _names(corpus: Corpus) -> tuple[str, object]:
    name = f"{corpus.key}-{fingerprint(corpus)}"
    return name, config.STORE_DIR / f"{name}.json"


def build(corpus: Corpus, progress: Callable[[int, int], None] | None = None) -> str:
    """İndeksi oluşturur. Yarım kaldıysa yalnızca eksik parçaları ekler."""
    missing = [str(p) for p in corpus.files if not p.exists()]
    if missing or not corpus.files:
        raise DocumentMissing(str(missing or corpus.label))

    name, meta_path = _names(corpus)
    docs = [build_document(p.name, extract_pages(p)) for p in corpus.files]
    chunks = [
        Chunk(f"{d}-{start}", d, start, end)
        for d, doc in enumerate(docs)
        for start, end in split(doc.text, config.CHUNK_CHARS, config.CHUNK_OVERLAP)
    ]
    collection = get_client().get_or_create_collection(
        name, configuration={"hnsw": {"space": "cosine", "ef_search": 200}}
    )
    done = set(collection.get(include=[])["ids"])
    todo = [c for c in chunks if c.id not in done]
    for i in range(0, len(todo), 64):
        batch = todo[i : i + 64]
        texts = [docs[c.doc].text[c.start : c.end] for c in batch]
        collection.add(
            ids=[c.id for c in batch],
            embeddings=embed(texts, config.EMBED_DOC_PREFIX),
            documents=texts,
            metadatas=[
                {
                    "source": docs[c.doc].name,
                    "page": docs[c.doc].pages(c.start, c.end)[0],
                }
                for c in batch
            ],
        )
        if progress:
            progress(len(done) + i + len(batch), len(chunks))

    # Metin dosyası en son yazılır: varsa indeks tamamlanmış demektir.
    payload = {
        "docs": [vars(d) for d in docs],
        "chunks": [[c.id, c.doc, c.start, c.end] for c in chunks],
    }
    tmp = meta_path.with_suffix(".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(meta_path)
    return name


def load(corpus: Corpus) -> Index:
    name, meta_path = _names(corpus)
    if not meta_path.exists():
        raise IndexNotReady(corpus.key)
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    docs = [Document(**d) for d in data["docs"]]
    chunks = [Chunk(*c) for c in data["chunks"]]
    try:
        collection = get_client().get_collection(name)
    except Exception as e:  # Chroma sürümüne göre hata türü değişiyor
        raise IndexNotReady(corpus.key) from e
    if collection.count() != len(chunks):
        raise IndexNotReady(corpus.key)
    bm25 = build_bm25(
        [tokenize(docs[c.doc].text[c.start : c.end], corpus.lang) for c in chunks]
    )
    return Index(corpus, docs, chunks, collection, bm25, {c.id: c for c in chunks})
