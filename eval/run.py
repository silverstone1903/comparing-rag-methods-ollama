"""Toplu test: bütün soruları bütün yöntemlerle cevaplar.

    uv run python -m eval.run                      # onaylı sorular, bütün yöntemler
    uv run python -m eval.run --limit 3 --name deneme --include-unreviewed
    uv run python -m eval.run --corpus honda --methods naive rerank

Her cevap hemen dosyaya yazılır. Durdurulursa aynı komut kaldığı yerden devam eder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from rag import config
from rag.config import CORPORA
from rag.index import DocumentMissing, IndexNotReady, load
from rag.methods import METHODS, answer, warm_up
from rag.questions import load_questions
from rag.results import answers_path, append_jsonl, current_answers, merge_config, run_config


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="RAG yöntemlerini toplu test eder")
    ap.add_argument("--name", default="ana", help="sonuç klasörünün adı")
    ap.add_argument("--corpus", nargs="+", choices=list(CORPORA), default=list(CORPORA))
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--limit", type=int, help="belge seti başına en fazla soru")
    ap.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="kontrol dosyasında henüz onaylanmamış Honda sorularını da kullan",
    )
    args = ap.parse_args()

    run_dir = config.RESULTS_DIR / args.name
    cfg_path = run_dir / "config.json"
    try:
        cfg = run_config(args.corpus)
    except DocumentMissing as e:
        print(f"Belge bulunamadı: {e}")
        return 2
    if cfg_path.exists():
        cfg = merge_config(json.loads(cfg_path.read_text(encoding="utf-8")), cfg)
        if cfg is None:
            print(f'"{args.name}" farklı ayarlarla çalıştırılmış. Yeni bir --name verin.')
            return 2

    jobs = []
    for key in args.corpus:
        corpus = CORPORA[key]
        try:
            index = load(corpus)
        except IndexNotReady:
            print(f"{key} indeksi hazır değil: uv run python -m rag {key}")
            return 2
        questions = load_questions(corpus)
        for state, why in (
            ("düzeltilecek", "düzeltme yazılmış, soru dosyasına henüz işlenmemiş"),
            ("değişmiş", "soru veya cevap hücresi değişmiş, soru dosyasıyla aynı değil"),
        ):
            ids = [q.id for q in questions if q.review == state]
            if ids:
                print(f"{corpus.label}: atlanıyor ({why}): {', '.join(ids)}")
        waiting = sum(q.review == "bekliyor" for q in questions)
        if waiting and not args.include_unreviewed:
            print(f"{corpus.label}: onay bekleyen {waiting} soru atlanıyor.")
        done = current_answers(args.name, corpus, questions)
        usable = [
            q
            for q in questions
            if q.review in ("onaylı", "gerekmez")
            or (args.include_unreviewed and q.review == "bekliyor")
        ][: args.limit]
        jobs += [
            (index, corpus, q, m)
            for q in usable
            for m in args.methods
            if (m, q.id) not in done
        ]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if not jobs:
        print("Yapılacak iş yok.")
        return 0

    print(f"{len(jobs)} cevap üretilecek. Modeller yükleniyor…", flush=True)
    warm_up(args.methods)
    start, failed = time.perf_counter(), 0
    for i, (index, corpus, q, m) in enumerate(jobs, 1):
        try:
            a = answer(index, m, q.question)
        except Exception as e:  # tek bir hata bütün testi durdurmasın
            failed += 1
            print(f"[{i}/{len(jobs)}] HATA {q.id} {m}: {e}", flush=True)
            if failed >= 5 and failed == i:
                print("İlk 5 cevabın hepsi hata verdi, duruyorum. Ollama çalışıyor mu?")
                return 1
            continue
        append_jsonl(
            answers_path(args.name, corpus),
            {
                "id": q.id,
                "method": m,
                "question": q.question,
                "text": a.text,
                "seconds": round(a.seconds, 3),
                "steps": [[n, round(s, 3)] for n, s in a.steps],
                "llm_calls": a.llm_calls,
                "prompt_tokens": a.prompt_tokens,
                "output_tokens": a.output_tokens,
                "truncated": a.truncated,
                "queries": a.queries,
                "sources": [vars(s) for s in a.sources],
            },
        )
        left = (time.perf_counter() - start) / i * (len(jobs) - i)
        print(f"[{i}/{len(jobs)}] {q.id} {m} {a.seconds:.1f} sn, kalan ~{left / 60:.0f} dk", flush=True)
    print(f"Bitti. Hata: {failed}. Sıradaki adım: uv run python -m eval.judge --name {args.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
