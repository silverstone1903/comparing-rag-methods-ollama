"""Cevapları puanlar: uv run python -m eval.judge --name ana

Puanlayıcı, cevabı yazan modelden farklıdır. İkisi ekran kartına birlikte
sığmadığı için bu adım toplu testten sonra, ayrı çalışır.
"""

from __future__ import annotations

import argparse
import sys

import ollama

from rag import config
from rag.config import CORPORA
from rag.judge import judge
from rag.questions import EXCLUDED, load_questions
from rag.results import (
    append_jsonl,
    current_answers,
    list_runs,
    read_jsonl,
    score_key,
    scores_path,
)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Toplu test cevaplarını puanlar")
    ap.add_argument("--name", default="ana")
    args = ap.parse_args()
    if args.name not in list_runs():
        print(f'"{args.name}" adlı test yok. Bulunanlar: {list_runs()}')
        return 2

    jobs = []
    for corpus in CORPORA.values():
        questions = load_questions(corpus)
        by_id = {q.id: q for q in questions}
        done = {s["key"] for s in read_jsonl(scores_path(args.name, corpus))}
        for (_, qid), row in current_answers(args.name, corpus, questions).items():
            q = by_id[qid]
            if q.review not in EXCLUDED and score_key(q, row) not in done:
                jobs.append((corpus, q, row))
    if not jobs:
        print("Puanlanacak yeni cevap yok.")
        return 0

    # Cevap yazan modeli bellekten çıkar, puanlayıcıya yer aç.
    ollama.generate(model=config.LLM_MODEL, keep_alive=0)
    failed = 0
    for i, (corpus, q, row) in enumerate(jobs, 1):
        try:
            result = judge(q, row, corpus.lang)
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(jobs)}] HATA {q.id} {row['method']}: {e}", flush=True)
            continue
        append_jsonl(
            scores_path(args.name, corpus),
            {"key": score_key(q, row), "id": q.id, "method": row["method"], **result},
        )
        print(f"[{i}/{len(jobs)}] {q.id} {row['method']}: {result['verdict']}", flush=True)
    ollama.generate(model=config.JUDGE_MODEL, keep_alive=0)
    print(f"Bitti. Hata: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
