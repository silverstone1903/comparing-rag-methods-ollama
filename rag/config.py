"""Bütün yöntemlerde aynı kalan ayarlar.

Karşılaştırmanın adil olması için bu değerler yönteme göre değişmez.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE_DIR = ROOT / ".chroma_v7"
RESULTS_DIR = ROOT / "eval" / "results"
QUESTIONS_DIR = ROOT / "eval" / "questions"

# Modeller
LLM_MODEL = "gemma3:12b"
EMBED_MODEL = "embeddinggemma:latest"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
JUDGE_MODEL = "qwen3-vl:8b-instruct"

# embeddinggemma bu öneklerle eğitildi; Ollama bunları kendiliğinden eklemez.
EMBED_QUERY_PREFIX = "task: search result | query: "
EMBED_DOC_PREFIX = "title: none | text: "

# Parçalama (karakter)
CHUNK_CHARS = 600
CHUNK_OVERLAP = 80
PARENT_CHARS = 1800

# Arama
CANDIDATES = 30  # birleştirme ve yeniden sıralama öncesi aday sayısı
RRF_K = 60
QUERY_VARIANTS = 3  # multi-query: özgün soruya eklenen ifade sayısı

# Üretim
CONTEXT_CHARS = 6000
LLM_OPTIONS = {"temperature": 0, "seed": 2026, "num_ctx": 8192, "num_predict": 600}
KEEP_ALIVE = "10m"


@dataclass(frozen=True)
class Corpus:
    key: str
    label: str
    lang: str  # "tr" | "en"
    files: tuple[Path, ...]
    questions: Path
    review: Path  # kontrol dosyası (.xlsx)
    review_required: bool  # onaylanmamış sorular teste girmesin mi?


_MM_DIR = ROOT / "eval" / "data" / "mmlongbench" / "pdf"
# Metni olmayan (taranmış) ve başka bir belgenin kopyası olan PDF'ler.
_MM_EXCLUDED = {
    "bdf54dxa.pdf",
    "NUS-FASS-Graduate-Guidebook-2021-small.pdf",
    "SAO-StudentSupport_Guidebook-Content.pdf",
    "mi_phone.pdf",
}

CORPORA: dict[str, Corpus] = {
    "honda": Corpus(
        key="honda",
        label="Honda Jazz manual (Turkish)",
        lang="tr",
        files=(ROOT / "uploads" / "Honda Jazz Kullanım Kılavuzu 2011.pdf",),
        questions=QUESTIONS_DIR / "honda_tr.jsonl",
        review=QUESTIONS_DIR / "honda_tr_kontrol_judge.xlsx",
        review_required=True,
    ),
    "guidebooks": Corpus(
        key="guidebooks",
        label="Product and travel guides (English)",
        lang="en",
        files=tuple(
            p for p in sorted(_MM_DIR.glob("*.pdf")) if p.name not in _MM_EXCLUDED
        ),
        questions=QUESTIONS_DIR / "guidebooks_en.jsonl",
        review=QUESTIONS_DIR / "guidebooks_en_kontrol.xlsx",
        review_required=False,
    ),
}

# Arayüzde dosya adı yerine gösterilen adlar.
DOC_TITLES = {
    "Honda Jazz Kullanım Kılavuzu 2011.pdf": "Honda Jazz owner's manual, 2011",
    "8dfc21ec151fb9d3578fc32d5c4e5df9.pdf": "College Board Search guide",
    "91521110100M_4K_UHD_Display_User_Manual_V1.1.pdf": "Winmate 4K UHD display manual",
    "DSA-278777.pdf": "Intel MCS-51 datasheet",
    "Guide-for-international-students-web.pdf": "Nottingham Trent University international guide",
    "guojixueshengshenghuozhinanyingwen9.1.pdf": "Tsinghua University international student guide",
    "honor_watch_gs_pro.pdf": "HONOR Watch GS Pro user guide",
    "Macbook_air.pdf": "MacBook Air user guide",
    "mmdetection-readthedocs-io-en-v2.18.0.pdf": "MMDetection 2.18 documentation",
    "nova_y70.pdf": "HUAWEI nova Y70 user guide",
    "obs-productdesc-en.pdf": "Huawei Cloud OBS service overview",
    "owners-manual-2170416.pdf": "Whirlpool refrigerator owner's manual",
    "san-francisco-11-contents.pdf": "Lonely Planet San Francisco",
    "Sinopolis-Chengdu.pdf": "Sinopolis: Chengdu city guide",
    "stereo_headset.pdf": "Sony WH-1000XM4 help guide",
    "StudentSupport_Guidebook.pdf": "NTU Singapore student support guidebook",
    "t480_ug_en.pdf": "ThinkPad T480 user guide",
    "User_Manual_1500S_Classic_EN.pdf": "WMF 1500 S coffee machine manual",
    "watch_d.pdf": "HUAWEI WATCH D user guide",
}


def doc_title(name: str) -> str:
    return DOC_TITLES.get(name, name)
