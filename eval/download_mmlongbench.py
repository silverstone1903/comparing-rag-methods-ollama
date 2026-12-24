"""MMLongBench-Doc veri setini (soru listesi + PDF'ler) indirir.

Varsayılan olarak yalnızca "Guidebook" (kılavuz) belgelerini alır.

Kullanım:
    python eval/download_mmlongbench.py
    python eval/download_mmlongbench.py --doc-type Guidebook "Academic paper"
    python eval/download_mmlongbench.py --list          # belge türlerini göster, PDF indirme

Gerekenler: requests, pandas, pyarrow

Çıktı (varsayılan: eval/data/mmlongbench/):
    questions_raw.parquet   veri setinin tamamının soruları (değiştirilmemiş)
    questions.jsonl         seçilen belge türlerinin soruları
    pdf/                    seçilen belgelerin PDF'leri

Yeniden çalıştırmak güvenlidir: boyutu ve SHA-256 özeti tutan dosyalar atlanır.
Not: Veri seti sayfasında lisans belirtilmemiş; PDF'leri yeniden dağıtmayın.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "yubo2333/MMLongBench-Doc"
# Sonuçlar tekrarlanabilsin diye sürüm sabitlendi.
REVISION = "2ff6aa9237fc777b6627dc57a486e9225ac5fb86"
PARQUET = "data/train-00000-of-00001.parquet"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"

DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "mmlongbench"
# Bu kaynak türleriyle yanıtlanan sorular yalnızca metinle çözülebilir.
TEXT_SOURCES = {"Pure-text (Plain-text)", "Generalized-text (Layout)", "Table"}
UNANSWERABLE = "Not answerable"


def make_session() -> requests.Session:
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=8))
    return session


def list_files(session: requests.Session, folder: str) -> dict[str, dict]:
    """Klasördeki dosyaların boyut ve SHA-256 bilgisini döndürür."""
    files: dict[str, dict] = {}
    url: str | None = f"{API}/{folder}"
    while url:
        r = session.get(url, timeout=60)
        r.raise_for_status()
        for item in r.json():
            if item["type"] == "file":
                files[item["path"]] = {
                    "size": item["size"],
                    "sha256": (item.get("lfs") or {}).get("oid"),
                }
        url = r.links.get("next", {}).get("url")
    return files


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, info: dict) -> bool:
    if not path.exists() or path.stat().st_size != info["size"]:
        return False
    return info["sha256"] is None or sha256_of(path) == info["sha256"]


def download(session: requests.Session, remote: str, dest: Path, info: dict) -> str:
    """Dosyayı indirir ve doğrular. "atlandı" veya "indirildi" döndürür."""
    if is_valid(dest, info):
        return "atlandı"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with session.get(f"{RAW}/{quote(remote)}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    if not is_valid(tmp, info):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("boyut veya SHA-256 özeti tutmuyor")
    tmp.replace(dest)
    return "indirildi"


def parse_list(value) -> list:
    """Veri setinde metin olarak saklanan listeleri ("[5, 6]") listeye çevirir."""
    if isinstance(value, str):
        return list(ast.literal_eval(value)) if value.strip() else []
    return list(value)


def to_record(qid: str, row) -> dict:
    sources = parse_list(row.evidence_sources)
    answerable = row.answer != UNANSWERABLE
    return {
        "id": qid,
        "doc_id": row.doc_id,
        "doc_type": row.doc_type,
        "question": row.question,
        "answer": row.answer,
        "answer_format": row.answer_format,
        "answerable": answerable,
        "evidence_pages": parse_list(row.evidence_pages),
        "evidence_sources": sources,
        "text_only": answerable and bool(sources) and set(sources) <= TEXT_SOURCES,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows konsolunda Türkçe karakterler
        stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="MMLongBench-Doc indirici")
    ap.add_argument("--doc-type", nargs="+", default=["Guidebook"], metavar="TÜR")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="belge türlerini göster ve çık")
    args = ap.parse_args()

    session = make_session()
    parquet_path = args.out / "questions_raw.parquet"
    download(session, PARQUET, parquet_path, list_files(session, "data")[PARQUET])
    df = pd.read_parquet(parquet_path)

    if args.list:
        summary = df.groupby("doc_type").agg(
            belge=("doc_id", "nunique"), soru=("question", "size")
        )
        print(summary.to_string())
        return 0

    unknown = set(args.doc_type) - set(df["doc_type"])
    if unknown:
        ap.error(f"bilinmeyen belge türü: {sorted(unknown)}. Türler için: --list")

    # Kimlik, veri setindeki satır numarasıdır; belge türü seçiminden etkilenmez.
    records = [
        to_record(f"mm-{row.Index:04d}", row)
        for row in df.itertuples()
        if row.doc_type in args.doc_type
    ]
    with open(args.out / "questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    remote_files = list_files(session, "documents")
    docs = sorted({r["doc_id"] for r in records})
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for doc in docs:
            remote = f"documents/{doc}"
            if remote not in remote_files:
                failed.append(doc)
                print(f"[HATA] {doc}: depoda bulunamadı")
                continue
            job = pool.submit(
                download, session, remote, args.out / "pdf" / doc, remote_files[remote]
            )
            jobs[job] = (doc, remote_files[remote]["size"])
        for i, job in enumerate(as_completed(jobs), 1):
            doc, size = jobs[job]
            try:
                print(f"[{i}/{len(jobs)}] {job.result()}: {doc} ({size / 1e6:.1f} MB)")
            except Exception as e:
                failed.append(doc)
                print(f"[{i}/{len(jobs)}] HATA: {doc}: {e}")

    print(
        f"\n{len(docs) - len(failed)}/{len(docs)} belge hazır, {len(records)} soru "
        f"({sum(r['text_only'] for r in records)} yalnızca metinle yanıtlanabilir, "
        f"{sum(not r['answerable'] for r in records)} belgede cevabı olmayan)"
    )
    print(f"Klasör: {args.out}")
    if failed:
        print("Eksik kalanlar için komutu yeniden çalıştırın:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
