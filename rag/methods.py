"""Karşılaştırılan altı yöntem.

Hepsi iki adımdan oluşur: `retrieve` bağlamı seçer, `generate` cevabı yazar.
İkinci adım bütün yöntemlerde aynıdır; fark yalnızca bağlamın seçilişindedir.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import ollama

from . import config
from .index import Chunk, Index

Hits = list[tuple[Chunk, float]]
_log = logging.getLogger(__name__)


@dataclass
class Source:
    doc: str
    pages: list[int]
    text: str
    score: float
    start: int = 0  # belge metnindeki konumu
    end: int = 0


@dataclass
class Retrieval:
    sources: list[Source] = field(default_factory=list)
    steps: list[tuple[str, float]] = field(default_factory=list)  # (ad, saniye)
    llm_calls: int = 0
    queries: list[str] = field(default_factory=list)  # multi-query ifadeleri

    @contextmanager
    def step(self, name: str):
        start = time.perf_counter()
        yield
        self.steps.append((name, time.perf_counter() - start))


@dataclass
class Answer:
    method: str
    question: str
    text: str
    sources: list[Source]
    steps: list[tuple[str, float]]
    llm_calls: int
    queries: list[str]
    prompt_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False  # cevap num_predict sınırına takıldı

    @property
    def seconds(self) -> float:
        return sum(s for _, s in self.steps)


# ---------------------------------------------------------------- bağlam seçimi
def _pack_chunks(index: Index, hits: Hits) -> list[Source]:
    """Parçaları sırayla, bölmeden, bağlam sınırına kadar ekler."""
    out, used = [], 0
    for chunk, score in hits:
        size = chunk.end - chunk.start
        if used + size > config.CONTEXT_CHARS:
            break
        doc = index.docs[chunk.doc]
        pages = doc.pages(chunk.start, chunk.end)
        out.append(
            Source(doc.name, pages, index.text(chunk), score, chunk.start, chunk.end)
        )
        used += size
    return out


def _parent_span(text: str, chunk: Chunk) -> tuple[int, int]:
    """Parçayı ortalayan, sözcük sınırına oturan geniş aralık."""
    extra = max(0, config.PARENT_CHARS - (chunk.end - chunk.start))
    start = max(0, chunk.start - extra // 2)
    end = min(len(text), start + config.PARENT_CHARS)
    start = max(0, end - config.PARENT_CHARS)
    while 0 < start < chunk.start and not text[start - 1].isspace():
        start += 1
    while chunk.end < end < len(text) and not text[end].isspace():
        end -= 1
    return start, end


def _pack_parents(index: Index, hits: Hits) -> list[Source]:
    """Geniş aralıkları ekler; aynı belgede çakışanları tek aralıkta birleştirir.

    Yeni bir geniş aralık sığmadığında kalan yer, sıradaki parçaların kendisiyle
    doldurulur; böylece bağlam diğer yöntemlerinkiyle aynı büyüklükte olur.
    """
    spans: list[list] = []  # [belge, başlangıç, bitiş, puan]
    full = False
    for chunk, score in hits:
        if any(s[0] == chunk.doc and s[1] <= chunk.start and chunk.end <= s[2] for s in spans):
            continue
        if full:
            size = chunk.end - chunk.start
            if sum(s[2] - s[1] for s in spans) + size > config.CONTEXT_CHARS:
                break
            spans.append([chunk.doc, chunk.start, chunk.end, score])
            continue
        start, end = _parent_span(index.docs[chunk.doc].text, chunk)
        overlapping = [
            s for s in spans if s[0] == chunk.doc and start <= s[2] and s[1] <= end
        ]
        merged = [
            chunk.doc,
            min([start, *(s[1] for s in overlapping)]),
            max([end, *(s[2] for s in overlapping)]),
            max([score, *(s[3] for s in overlapping)]),
        ]
        rest = [s for s in spans if s not in overlapping]
        used = sum(s[2] - s[1] for s in rest) + merged[2] - merged[1]
        if used > config.CONTEXT_CHARS:
            full = True
            size = chunk.end - chunk.start
            if sum(s[2] - s[1] for s in spans) + size > config.CONTEXT_CHARS:
                break
            spans.append([chunk.doc, chunk.start, chunk.end, score])
            continue
        # Birleşen aralık, ilk bulunanın sırasını korur.
        at = spans.index(overlapping[0]) if overlapping else len(spans)
        spans = [s for s in spans[:at] if s not in overlapping] + [merged] + [
            s for s in spans[at:] if s not in overlapping
        ]
    return [
        Source(
            index.docs[d].name,
            index.docs[d].pages(start, end),
            index.docs[d].text[start:end],
            score,
            start,
            end,
        )
        for d, start, end, score in spans
    ]


def _fuse(rankings: list[Hits]) -> Hits:
    """Reciprocal Rank Fusion: puanları değil, sıraları birleştirir."""
    scores: dict[Chunk, float] = {}
    for hits in rankings:
        for rank, (chunk, _) in enumerate(hits, 1):
            scores[chunk] = scores.get(chunk, 0.0) + 1 / (config.RRF_K + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


# ---------------------------------------------------------------- reranker
_reranker = None
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker
    with _reranker_lock:
        if _reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            cuda = torch.cuda.is_available()
            _reranker = CrossEncoder(
                config.RERANK_MODEL,
                device="cuda" if cuda else "cpu",
                max_length=512,
                model_kwargs={"dtype": torch.float16 if cuda else torch.float32},
            )
        return _reranker


# ---------------------------------------------------------------- bozulan model
class BrokenModel(RuntimeError):
    """Ollama'daki model anlamsız çıktı üretiyor."""


def _check(text: str) -> None:
    """Gemma bellekte bozulduğunda yalnızca "<unused41>" gibi boş belirteçler üretir."""
    if "<unused" in text:
        raise BrokenModel("The model returned unreadable output (<unused…>), even after a reload.")


def _is_broken(error: Exception) -> bool:
    """Modeli yeniden yükleyince geçebilecek hatalar: bozuk çıktı ve ekran kartı hataları."""
    if isinstance(error, BrokenModel):
        return True
    message = str(error)
    return isinstance(error, ollama.ResponseError) and any(
        sign in message
        for sign in (
            "token repeat limit",
            "empty grammar stack",
            "CUDA error",
            "while running the model",
            "has terminated",
        )
    )


def unload(model: str) -> None:
    """Modeli bellekten çıkarır ve çıkmasını bekler; bozulma ancak böyle geçiyor."""
    try:
        ollama.generate(model=model, keep_alive=0)
    except ollama.ResponseError:
        pass  # model süreci zaten çökmüş olabilir
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if model not in {m.model for m in ollama.ps().models}:
            break
        time.sleep(0.3)


def _reload_llm() -> None:
    _log.warning("%s hata verdi, yeniden yükleniyor.", config.LLM_MODEL)
    unload(config.LLM_MODEL)
    _ping()


def _ping() -> str:
    res = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": "Merhaba"}],
        options={**config.LLM_OPTIONS, "num_predict": 1},
        keep_alive=config.KEEP_ALIVE,
    )
    return res.message.content or ""


# ---------------------------------------------------------------- yöntemler
def _no_rag(index: Index, question: str) -> Retrieval:
    return Retrieval()


def _naive(index: Index, question: str) -> Retrieval:
    r = Retrieval()
    with r.step("Embedding search"):
        r.sources = _pack_chunks(index, index.dense(question, config.CANDIDATES))
    return r


def _parent_child(index: Index, question: str) -> Retrieval:
    r = Retrieval()
    with r.step("Embedding search"):
        r.sources = _pack_parents(index, index.dense(question, config.CANDIDATES))
    return r


def _hybrid_hits(index: Index, question: str, r: Retrieval) -> Hits:
    with r.step("Embedding search"):
        dense = index.dense(question, config.CANDIDATES)
    with r.step("BM25 search"):
        lexical = index.lexical(question, config.CANDIDATES)
    return _fuse([dense, lexical])


def _hybrid(index: Index, question: str) -> Retrieval:
    r = Retrieval()
    r.sources = _pack_chunks(index, _hybrid_hits(index, question, r))
    return r


def _hybrid_rerank(index: Index, question: str) -> Retrieval:
    r = Retrieval()
    hits = _hybrid_hits(index, question, r)[: config.CANDIDATES]
    with r.step("Reranking"):
        pairs = [(question, index.text(c)) for c, _ in hits]
        scores = get_reranker().predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(hits, scores), key=lambda x: -float(x[1]))
        r.sources = _pack_chunks(index, [(c, float(s)) for (c, _), s in ranked])
    return r


_VARIANT_PROMPT = {
    "tr": (
        "Aşağıdaki soruyu, bir belgede arama yapmak için {n} farklı biçimde yeniden yaz. "
        "Anlamı koru; eş anlamlı sözcükler ve belgede geçebilecek teknik terimler kullan. "
        "Soruyu cevaplama.\n\nSoru: {q}"
    ),
    "en": (
        "Rewrite the question below in {n} different ways for searching a document. "
        "Keep the meaning; use synonyms and technical terms the document may use. "
        "Do not answer the question.\n\nQuestion: {q}"
    ),
}


def _variants(question: str, lang: str) -> list[str]:
    schema = {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": config.QUERY_VARIANTS,
                "maxItems": config.QUERY_VARIANTS,
            }
        },
        "required": ["queries"],
    }
    prompt = _VARIANT_PROMPT[lang].format(n=config.QUERY_VARIANTS, q=question)
    res = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        options=config.LLM_OPTIONS,
        keep_alive=config.KEEP_ALIVE,
    )
    _check(res.message.content or "")
    try:
        queries = json.loads(res.message.content)["queries"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []  # yarım kalan JSON: yalnızca özgün soruyla devam edilir
    unique = dict.fromkeys(q.strip() for q in queries if q.strip())
    return [q for q in unique if q != question][: config.QUERY_VARIANTS]


def _multi_query(index: Index, question: str) -> Retrieval:
    r = Retrieval(llm_calls=1)
    for last_try in (False, True):
        try:
            with r.step("Writing search phrases"):
                r.queries = _variants(question, index.corpus.lang)
            break
        except Exception as e:
            if last_try or not _is_broken(e):
                raise
            _reload_llm()
    with r.step("Embedding search"):
        rankings = [index.dense(q, config.CANDIDATES) for q in [question, *r.queries]]
        r.sources = _pack_chunks(index, _fuse(rankings))
    return r


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    summary: str
    retrieve: Callable[[Index, str], Retrieval]


METHODS: dict[str, Method] = {
    m.key: m
    for m in (
        Method("none", "No RAG", "The model answers from memory, without seeing the documents.", _no_rag),
        Method("naive", "Naive", "Finds the passages whose meaning is closest to the question.", _naive),
        Method("parent", "Parent-child", "Finds small passages, then sends the wider text around them.", _parent_child),
        Method("hybrid", "Hybrid", "Combines meaning-based search with exact word matching (BM25).", _hybrid),
        Method("rerank", "Hybrid + reranker", "Hybrid search, then a second model reorders the best 30 passages.", _hybrid_rerank),
        Method("multi", "Multi-query", "Rewrites the question three ways and searches with all of them.", _multi_query),
    )
}

# ---------------------------------------------------------------- cevap üretimi
NOT_FOUND = {"tr": "Kaynaklarda bulunamadı.", "en": "Not found in the sources."}

_SYSTEM = {
    "tr": (
        "Soruyu yalnızca aşağıdaki kaynaklara dayanarak, Türkçe ve kısa cevapla. "
        "Sorunun bütün bölümlerini cevapla ve kullandığın kaynakları [1] biçiminde belirt. "
        f'Cevap kaynaklarda yoksa yalnızca "{NOT_FOUND["tr"]}" yaz; tahmin yürütme.\n\n'
        "KAYNAKLAR:\n{context}"
    ),
    "en": (
        "Answer the question briefly, using only the sources below. "
        "Answer every part of the question and cite the sources you use as [1]. "
        f'If the answer is not in the sources, write only "{NOT_FOUND["en"]}"; do not guess.\n\n'
        "SOURCES:\n{context}"
    ),
}
_SYSTEM_NO_RAG = {
    "tr": (
        "Soruyu kendi bilginle, Türkçe ve kısa cevapla. "
        f'Cevabı bilmiyorsan yalnızca "{NOT_FOUND["tr"]}" yaz; tahmin yürütme.'
    ),
    "en": (
        "Answer the question briefly from your own knowledge. "
        f'If you do not know, write only "{NOT_FOUND["en"]}"; do not guess.'
    ),
}


def prompt_signature() -> str:
    """Yönergelerin özeti; değişirse eski cevaplarla yenileri karışmaz."""
    parts = [_VARIANT_PROMPT, _SYSTEM, _SYSTEM_NO_RAG, NOT_FOUND]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:12]


def build_messages(question: str, sources: list[Source], lang: str, rag: bool) -> list[dict]:
    if rag:
        page = "s." if lang == "tr" else "p."
        context = "\n\n".join(
            f"[{i}] ({s.doc}, {page} {', '.join(map(str, s.pages))})\n{s.text}"
            for i, s in enumerate(sources, 1)
        )
        # format() değil: belge metninde süslü parantez olabilir.
        system = _SYSTEM[lang].replace("{context}", context)
    else:
        system = _SYSTEM_NO_RAG[lang]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def stream_answer(
    index: Index, method: Method, question: str, retrieval: Retrieval, result: Answer
) -> Iterator[str]:
    """Cevabı parça parça verir; bitince `result` nesnesini doldurur."""
    messages = build_messages(
        question, retrieval.sources, index.corpus.lang, rag=method.key != "none"
    )
    for last_try in (False, True):
        start = time.perf_counter()  # yeniden yükleme süresi yönteme yazılmaz
        try:
            for part in ollama.chat(
                model=config.LLM_MODEL,
                messages=messages,
                stream=True,
                options=config.LLM_OPTIONS,
                keep_alive=config.KEEP_ALIVE,
            ):
                if part.message.content:
                    _check(part.message.content)
                    result.text += part.message.content
                    yield part.message.content
                if part.done:
                    result.prompt_tokens = part.prompt_eval_count or 0
                    result.output_tokens = part.eval_count or 0
                    result.truncated = part.done_reason == "length"
            break
        except Exception as e:
            # Metnin bir kısmı ekrana yazıldıysa sessizce baştan başlanmaz.
            if last_try or result.text or not _is_broken(e):
                raise
            _reload_llm()
    result.text = result.text.strip()
    result.steps.append(("Writing the answer", time.perf_counter() - start))
    result.llm_calls += 1


def new_answer(method: Method, question: str, retrieval: Retrieval) -> Answer:
    return Answer(
        method=method.key,
        question=question,
        text="",
        sources=retrieval.sources,
        steps=list(retrieval.steps),
        llm_calls=retrieval.llm_calls,
        queries=retrieval.queries,
    )


def answer(index: Index, method_key: str, question: str) -> Answer:
    """Akış gerektirmeyen kullanım (toplu test)."""
    method = METHODS[method_key]
    retrieval = method.retrieve(index, question)
    result = new_answer(method, question, retrieval)
    for _ in stream_answer(index, method, question, retrieval, result):
        pass
    return result


def warm_up(methods: list[str] | None = None) -> None:
    """Modelleri önceden yükler; ilk sorunun süresi şişmesin."""
    keys = methods or list(METHODS)
    ollama.embed(model=config.EMBED_MODEL, input="ısınma", keep_alive=config.KEEP_ALIVE)
    if "<unused" in _ping():
        _reload_llm()
    if "rerank" in keys:
        get_reranker().predict([("ısınma", "ısınma")], show_progress_bar=False)
