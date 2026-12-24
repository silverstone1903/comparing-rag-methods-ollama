"""Toplu test sonuçlarının dosya düzeni ve özet tabloları.

eval/results/<ad>/config.json            testin ayarları
eval/results/<ad>/<belge seti>.jsonl      cevaplar (satır başına bir cevap)
eval/results/<ad>/<belge seti>.puan.jsonl yerel modelin puanları
eval/results/<ad>/<belge seti>.reviewed.jsonl bağımsız denetimin kararları (varsa)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .config import CORPORA, Corpus
from .index import Document, fingerprint
from .judge import signature as judge_signature
from .methods import Source, prompt_signature
from .questions import EXCLUDED, Question, score_sources


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


def run_config(corpora: list[str]) -> dict:
    """Sonucu etkileyen ayarlar; farklı ayarların cevapları karışmasın diye."""
    return {
        "llm": config.LLM_MODEL,
        "embed": config.EMBED_MODEL,
        "query_prefix": config.EMBED_QUERY_PREFIX,
        "prompts": prompt_signature(),
        "bm25": "lucene-idf",
        "rerank": config.RERANK_MODEL,
        "options": config.LLM_OPTIONS,
        "chunk": [config.CHUNK_CHARS, config.CHUNK_OVERLAP],
        "parent": config.PARENT_CHARS,
        "candidates": config.CANDIDATES,
        "rrf_k": config.RRF_K,
        "variants": config.QUERY_VARIANTS,
        "context": config.CONTEXT_CHARS,
        "index": {k: fingerprint(CORPORA[k]) for k in corpora},
    }


def merge_config(old: dict, new: dict) -> dict | None:
    """Aynı teste yeni belge seti eklenebilir; ortak ayarlar farklıysa None döner."""
    index = {**old.get("index", {}), **new["index"]}
    same_index = all(index[k] == v for k, v in old.get("index", {}).items())
    rest = {k: v for k, v in old.items() if k != "index"}
    if not same_index or rest != {k: v for k, v in new.items() if k != "index"}:
        return None
    return {**new, "index": index}


def list_runs() -> list[str]:
    if not config.RESULTS_DIR.exists():
        return []
    runs = [p.parent for p in config.RESULTS_DIR.glob("*/config.json")]
    return [p.name for p in sorted(runs, key=lambda p: -p.stat().st_mtime)]


def answers_path(run: str, corpus: Corpus) -> Path:
    return config.RESULTS_DIR / run / f"{corpus.key}.jsonl"


def scores_path(run: str, corpus: Corpus) -> Path:
    return config.RESULTS_DIR / run / f"{corpus.key}.puan.jsonl"


def reviewed_path(run: str, corpus: Corpus) -> Path:
    return config.RESULTS_DIR / run / f"{corpus.key}.reviewed.jsonl"


def has_review(run: str) -> bool:
    return any(reviewed_path(run, c).exists() for c in CORPORA.values())


def read_jsonl(path: Path) -> list[dict]:
    """Yazma sırasında yarım kalmış son satırı atlar."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Önceki yazma yarım kaldıysa yeni kayıt o satıra yapışmasın.
    broken = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            broken = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if broken else "") + json.dumps(row, ensure_ascii=False) + "\n")


def current_answers(run: str, corpus: Corpus, questions: list[Question]) -> dict:
    """(yöntem, soru id) -> cevap. Metni sonradan değişen soruların cevabı sayılmaz."""
    by_id = {q.id: q for q in questions}
    return {
        (r["method"], r["id"]): r
        for r in read_jsonl(answers_path(run, corpus))
        if r["id"] in by_id and r["question"] == by_id[r["id"]].question
    }


def score_key(question: Question, row: dict) -> str:
    """Cevap, kaynaklar, beklenen cevap veya puanlayıcı değişirse puan geçersiz olur."""
    return digest(
        judge_signature(),
        row["method"],
        question.id,
        question.question,
        question.answer,
        *question.key_facts,
        row["text"],
        *(s["text"] for s in row["sources"]),
    )


def _local_facts(question: Question, score: dict) -> list[tuple[str, str]]:
    """Yerel puanlayıcının her temel bilgi için kararı; gerekçe metninden okunur."""
    reason = score.get("reason") or ""
    if not question.key_facts or score.get("verdict") in (None, "bilgi_yok"):
        return []
    return [
        (
            fact,
            "contradicted"
            if f"Çelişiyor: {fact}" in reason
            else "missing"
            if f"Eksik: {fact}" in reason
            else "present",
        )
        for fact in question.key_facts
    ]


def _verdict(statuses: list[str]) -> tuple[str, float]:
    found = statuses.count("present")
    if found == len(statuses):
        return "dogru", 1.0
    wrong = "contradicted" in statuses or not found
    return ("yanlis" if wrong else "kismi"), found / len(statuses)


def load_frame(
    run: str,
    corpus: Corpus,
    questions: list[Question],
    docs: list[Document],
    reviewed: bool = False,
) -> pd.DataFrame:
    """Soru x yöntem başına bir satır; henüz puanlanmayanlarda `verdict` boştur.

    `reviewed`: varsa bağımsız denetimin kararları kullanılır. Denetim yalnızca aynı
    cevap ve aynı temel bilgiler için geçerlidir; diğer satırlarda yerel puan kalır.
    """
    by_id = {q.id: q for q in questions if q.review not in EXCLUDED}
    scores = {s["key"]: s for s in read_jsonl(scores_path(run, corpus))}
    reviews = (
        {(r["method"], r["id"]): r for r in read_jsonl(reviewed_path(run, corpus))}
        if reviewed
        else {}
    )
    rows = []
    for (method, qid), r in current_answers(run, corpus, questions).items():
        if qid not in by_id:
            continue
        q = by_id[qid]
        s = scores.get(score_key(q, r), {})
        verdict, coverage, facts = s.get("verdict"), s.get("coverage"), _local_facts(q, s)
        review = reviews.get((method, qid))
        if (
            review
            and review["answer"] == r["text"]
            and [f["fact"] for f in review["facts"]] == q.key_facts
        ):
            facts = [(f["fact"], f["status"]) for f in review["facts"]]
            verdict, coverage = _verdict([status for _, status in facts])
        # Kanıt sayfaları sonradan düzeltilebilir; ölçüm her seferinde yeniden yapılır.
        sources = [Source(**src) for src in r["sources"]]
        evidence = (score_sources(q, sources, docs) if method != "none" else None) or {}
        rows.append(
            {
                "corpus": corpus.key,
                "method": method,
                "id": qid,
                "type": q.type,
                "answerable": q.answerable,
                "question": q.question,
                "expected": q.answer,
                "answer": r["text"],
                "verdict": verdict,
                "coverage": coverage,
                "facts": facts,
                "grounded": s.get("grounded"),
                "recall": evidence.get("recall"),
                "complete": evidence.get("complete"),
                "rr": evidence.get("rr"),
                "seconds": r["seconds"],
                "llm_calls": r["llm_calls"],
                "sources": r["sources"],
                "queries": r["queries"],
            }
        )
    return pd.DataFrame(rows)


def coverage_gain(frame: pd.DataFrame, baseline: str = "naive") -> pd.DataFrame:
    """Her yöntemin bilgi kapsamı farkı (puan) ve %95 güven aralığı.

    Yöntemler aynı soruları cevapladığı için fark soru soru alınır (eşleştirilmiş
    bootstrap); iki ortalamayı ayrı ayrı karşılaştırmak aralığı gereksiz genişletirdi.
    """
    wide = (
        frame[frame["answerable"]]
        .assign(key=lambda d: d["corpus"] + d["id"], coverage=lambda d: d["coverage"].astype(float))
        .pivot(index="key", columns="method", values="coverage")
        .dropna()
    )
    rng = np.random.default_rng(0)
    rows = []
    for method in wide.columns.drop(baseline, errors="ignore"):
        if baseline not in wide or method == "none" or wide.empty:
            continue
        diff = 100 * (wide[method] - wide[baseline]).to_numpy()
        means = diff[rng.integers(0, len(diff), (10_000, len(diff)))].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append({"method": method, "gain": diff.mean(), "low": low, "high": high})
    return pd.DataFrame(rows, columns=["method", "gain", "low", "high"])
