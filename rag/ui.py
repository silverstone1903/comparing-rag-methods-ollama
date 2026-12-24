"""Arayüz sayfalarının ortak parçaları."""

from __future__ import annotations

import streamlit as st

from . import config
from .config import CORPORA, doc_title
from .index import Document, DocumentMissing, Index, IndexNotReady, fingerprint, load
from .methods import METHODS
from .questions import Question, score_sources

VERDICTS = {
    "dogru": ("Correct", ":material/check_circle:", "green"),
    "kismi": ("Partly correct", ":material/remove_circle:", "orange"),
    "yanlis": ("Wrong", ":material/cancel:", "red"),
}


@st.cache_resource(show_spinner="Opening the index…", max_entries=len(CORPORA))
def _load(key: str, version: str) -> Index:
    """`version` yalnızca önbellek anahtarıdır: ayar veya belge değişince yeniden açılır."""
    return load(CORPORA[key])


def get_index(key: str) -> Index | None:
    """İndeksi açar; hazır değilse ne yapılacağını yazar."""
    try:
        return _load(key, fingerprint(CORPORA[key]))
    except DocumentMissing as e:
        st.error(str(e), title=f"{CORPORA[key].label}: document not found")
        return None
    except IndexNotReady:
        st.warning(
            f"Run this in a terminal: `uv run python -m rag {key}`",
            title=f"{CORPORA[key].label} is not indexed yet",
        )
        return None


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def methods_help() -> None:
    """Altı yöntemin kısa açıklaması; sayfayı kalabalıklaştırmadan, istenince açılır."""
    with st.popover("What do these methods do?", icon=":material/help:", type="tertiary"):
        st.table(
            {m.label: m.summary for m in METHODS.values()},
            border="horizontal",
            alt="Short description of each method",
        )


def evidence_badge(question: Question | None, sources: list, docs: list[Document]) -> None:
    """Test sorularında, doğru kanıtın modele ulaşıp ulaşmadığını gösterir."""
    score = score_sources(question, sources, docs) if question and sources else None
    if score is None:
        return
    help_text = "Whether the passages sent to the model contain the text that answers the question."
    if score["complete"]:
        st.badge("Evidence retrieved", icon=":material/check:", color="green", help=help_text)
    elif score["recall"]:
        st.badge("Evidence partly retrieved", icon=":material/remove:", color="orange", help=help_text)
    else:
        st.badge("Evidence missed", icon=":material/close:", color="red", help=help_text)


def verdict_badge(verdict: str | None, answerable: bool) -> None:
    if not isinstance(verdict, str):
        st.badge("Not scored", icon=":material/hourglass_empty:", color="gray")
    elif verdict == "bilgi_yok":
        # Cevabı olmayan soruda bulunamadı demek doğru, olanda ise yanlıştır.
        if answerable:
            st.badge("Wrongly said “not found”", icon=":material/cancel:", color="red")
        else:
            st.badge("Correctly said “not found”", icon=":material/check_circle:", color="green")
    elif verdict == "yanlis" and not answerable:
        st.badge("Made up an answer", icon=":material/cancel:", color="red")
    else:
        label, icon, color = VERDICTS[verdict]
        st.badge(label, icon=icon, color=color)


def show_sources(sources: list, question: Question | None, docs: list[Document]) -> None:
    """Modele giden parçalar; test sorularında kanıtı içerenler işaretlenir."""
    if not sources:
        return
    hits = []
    for i, s in enumerate(sources, 1):
        score = score_sources(question, [s], docs) if question else None
        if score and score["recall"]:
            hits.append(i)
    label = f"Sources ({len(sources)})"
    if hits:
        label += f", evidence in {', '.join(f'[{i}]' for i in hits)}"
    with st.expander(label, icon=":material/article:"):
        with st.container(height=360, border=False):
            for i, s in enumerate(sources, 1):
                pages = ", ".join(map(str, s.pages))
                badge = " :green-badge[:material/check: Has evidence]" if i in hits else ""
                st.markdown(f"**[{i}]** {doc_title(s.doc)}, p. {pages}{badge}")
                st.text(s.text)


def models_line() -> str:
    return (
        f"{config.LLM_MODEL} writes every answer, so only the retrieval differs. "
        "Everything runs on this computer."
    )
