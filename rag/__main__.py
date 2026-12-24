"""İndeksleri oluşturur: `uv run python -m rag [honda] [guidebooks]`"""

from __future__ import annotations

import sys
import time

from .config import CORPORA
from .index import DocumentMissing, build, load


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows konsolunda Türkçe karakterler
        stream.reconfigure(encoding="utf-8", errors="replace")
    keys = sys.argv[1:] or list(CORPORA)
    unknown = [k for k in keys if k not in CORPORA]
    if unknown:
        print(f"Bilinmeyen: {unknown}. Seçenekler: {list(CORPORA)}")
        return 2
    for key in keys:
        start = time.perf_counter()
        try:
            name = build(
                CORPORA[key],
                lambda done, total: print(f"\r{key}: {done}/{total} parça", end="", flush=True),
            )
        except DocumentMissing as e:
            print(f"{key}: belge bulunamadı: {e}")
            return 1
        index = load(CORPORA[key])
        print(
            f"\n{name}: {len(index.docs)} belge, {len(index.chunks)} parça hazır "
            f"({time.perf_counter() - start:.0f} sn)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
