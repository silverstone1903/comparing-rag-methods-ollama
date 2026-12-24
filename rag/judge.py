"""Cevap puanlama: puanlayıcı modelin yönergeleri ve kararları."""

from __future__ import annotations

import hashlib
import json
import re

import ollama

from . import config
from .methods import NOT_FOUND, _is_broken, unload

OPTIONS = {"temperature": 0, "seed": 2026, "num_ctx": 8192, "num_predict": 300}

_CORRECT = """Bir soru-cevap sistemini puanlıyorsun. Cevabı yalnızca BEKLENEN CEVAP ile karşılaştır; kendi bilgini kullanma.

SORU: {question}
BEKLENEN CEVAP: {expected}
SİSTEMİN CEVABI: {answer}

Karar:
- "dogru": Beklenen cevaptaki bütün bilgiler var ve çelişki yok. Fazladan ayrıntı, farklı ifade, farklı dil veya birim yazımı hata değildir.
- "kismi": Beklenen bilgilerin bir kısmı var, bir kısmı eksik; ama yanlış bilgi yok.
- "yanlis": Beklenen cevapla çelişiyor veya soruyu cevaplamıyor.
- "bilgi_yok": Sistem yalnızca bilginin bulunamadığını söylüyor.
Önce kısa bir gerekçe, sonra karar yaz."""

_UNANSWERABLE = """Bir soru-cevap sistemini puanlıyorsun. Aşağıdaki sorunun cevabı belgede YOKTUR.

SORU: {question}
SİSTEMİN CEVABI: {answer}

Karar:
- "bilgi_yok": Sistem istenen bilginin bulunmadığını açıkça söylüyor (yanında ilgili başka bilgi verse bile).
- "yanlis": Sistem soruya sanki cevap varmış gibi somut bir cevap veriyor.
Önce kısa bir gerekçe, sonra karar yaz."""

_GROUNDED = """Cevaptaki bilgilerin kaynaklarda geçip geçmediğini denetliyorsun. Kendi bilgini kullanma; cevabın soruya uygun olup olmadığını değerlendirme.

KAYNAKLAR:
{context}

CEVAP: {answer}

Karar:
- "tam": Cevaptaki bütün iddialar kaynaklarda geçiyor.
- "kismi": Bazı iddialar kaynaklarda geçmiyor.
- "yok": Temel iddia kaynaklarda geçmiyor veya kaynaklarla çelişiyor.
Önce kısa bir gerekçe, sonra karar yaz."""


_FACT = """Bir cevabın tek bir bilgiyi içerip içermediğini denetliyorsun. Kendi bilgini kullanma.

SORU: {question}
ARANAN BİLGİ: {fact}
CEVAP: {answer}

Önce "ifade" alanına, cevabın bu bilgiyle ilgili bölümünü aynen kopyala (yoksa boş bırak). Sonra karar ver:
- "var": Cevap aranan bilgiyi aynı anlamda söylüyor. Farklı ifade, farklı dil ve birim yazımı sorun değildir; sayılar aynı olmalıdır.
- "celiski": Cevap aynı konuda farklı bir sayı, sıra, koşul veya sonuç söylüyor.
- "yok": Cevap bu konudan söz etmiyor."""


_CONFLICT = """İki ifadeyi karşılaştır. Kendi bilgini kullanma.

A: {fact}
B: {excerpt}

- "uyumlu": B, A'daki bilgiyi içeriyor; sözcükler veya dil farklı olabilir, B daha fazla ayrıntı verebilir.
- "eksik": B, A'daki bilgiyi söylemiyor ama tersini de söylemiyor.
- "zit": İkisi aynı anda doğru olamaz; örneğin aynı şey için farklı sayı veya ters bir sonuç veriyorlar.
Önce kısa bir gerekçe, sonra karar yaz."""


def chat_json(prompt: str, properties: dict, model: str | None = None) -> dict:
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    model = model or config.JUDGE_MODEL
    crashed = False
    for num_predict in (OPTIONS["num_predict"], 1000, 1000):
        call = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options={**OPTIONS, "num_predict": num_predict},
            keep_alive=config.KEEP_ALIVE,
        )
        try:
            res = ollama.chat(**call)
        except Exception as e:
            if crashed or not _is_broken(e):
                raise
            crashed = True  # ekran kartı hatası: yeniden yükleyip bir kez daha dene
            unload(model)
            continue
        try:
            out = json.loads(res.message.content)
        except json.JSONDecodeError:
            continue
        if all(key in out for key in properties):
            return out
    raise ValueError("puanlayıcı geçerli bir karar üretmedi")


_REASON = {"type": "string", "maxLength": 400}


def ask(prompt: str, options: list[str], model: str | None = None) -> tuple[str, str]:
    out = chat_json(
        prompt,
        {"gerekce": _REASON, "karar": {"type": "string", "enum": options}},
        model,
    )
    return out["karar"], out["gerekce"]


def _letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def ask_facts(question: str, facts: list[str], answer: str) -> tuple[list[str], str]:
    """Her temel bilgi için "var", "yok" veya "celiski".

    Bilgiler tek tek sorulur; hepsi birden sorulunca küçük modeller yanlış
    sayıları gözden kaçırıyor.
    """
    decisions, missing = [], []
    for fact in facts:
        out = chat_json(
            _FACT.format(question=question, fact=fact, answer=answer),
            {
                "ifade": {"type": "string", "maxLength": 300},
                "karar": {"type": "string", "enum": ["var", "celiski", "yok"]},
            },
        )
        decision, excerpt = out["karar"], _letters(out["ifade"])
        # Küçük modeller doğru veya eksik bilgiye de "çelişiyor" diyebiliyor. Çelişki,
        # cevapta gerçekten geçen bir ifadeye dayanmalı ve ayrıca doğrulanmalı.
        if decision == "celiski":
            if not excerpt or excerpt not in _letters(answer):
                decision = "yok"
            else:
                verdict, _ = ask(
                    _CONFLICT.format(fact=fact, excerpt=out["ifade"]),
                    ["uyumlu", "eksik", "zit"],
                )
                decision = {"uyumlu": "var", "eksik": "yok", "zit": "celiski"}[verdict]
                # Beklenen sayı cevapta yoksa "uyumlu" kararına güvenilmez.
                if decision == "var" and not _numbers(fact) <= _numbers(answer):
                    decision = "celiski"
        decisions.append(decision)
        if decision != "var":
            missing.append(
                ("Çelişiyor: " if decision == "celiski" else "Eksik: ") + fact
            )
    return decisions, " ".join(missing) or "Beklenen bilgilerin hepsi var."


def grounded_prompt(texts: list[str], answer: str) -> str:
    context = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    return _GROUNDED.replace("{answer}", answer).replace("{context}", context)


def is_refusal(text: str, lang: str) -> bool:
    return (
        text.strip().strip('"').rstrip(".").lower()
        == NOT_FOUND[lang].rstrip(".").lower()
    )


def judge(question, row: dict, lang: str) -> dict:
    """Bir cevabı puanlar.

    verdict: dogru | kismi | yanlis | bilgi_yok
    coverage: cevaptaki temel bilgilerin oranı (yalnızca temel bilgisi yazılmış sorularda)
    grounded: tam | kismi | yok | None
    """
    text = row["text"]
    out = {
        "verdict": "yanlis",
        "reason": "Boş cevap",
        "coverage": None,
        "grounded": None,
    }
    if question.key_facts:
        out["coverage"] = 0.0
    if not text:
        return out
    if is_refusal(text, lang):
        return {**out, "verdict": "bilgi_yok", "reason": "Bulunamadığını söyledi"}
    if not question.answerable:
        out["verdict"], out["reason"] = ask(
            _UNANSWERABLE.format(question=question.question, answer=text),
            ["bilgi_yok", "yanlis"],
        )
    elif question.key_facts:
        decisions, out["reason"] = ask_facts(
            question.question, question.key_facts, text
        )
        found = decisions.count("var")
        out["coverage"] = found / len(decisions)
        if "celiski" in decisions or not found:
            out["verdict"] = "yanlis"
        else:
            out["verdict"] = "dogru" if found == len(decisions) else "kismi"
    else:
        out["verdict"], out["reason"] = ask(
            _CORRECT.format(
                question=question.question, expected=question.answer, answer=text
            ),
            ["dogru", "kismi", "yanlis", "bilgi_yok"],
        )
    if row["sources"] and out["verdict"] != "bilgi_yok":
        out["grounded"], _ = ask(
            grounded_prompt([s["text"] for s in row["sources"]], text),
            ["tam", "kismi", "yok"],
        )
    return out


def signature() -> str:
    """Puanlayıcının özeti; model veya yönerge değişirse eski puanlar geçersiz olur."""
    parts = [
        config.JUDGE_MODEL,
        OPTIONS,
        _CORRECT,
        _UNANSWERABLE,
        _GROUNDED,
        _FACT,
        _CONFLICT,
    ]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[
        :12
    ]
