import streamlit as st

from rag.config import CORPORA
from rag.methods import METHODS, new_answer, stream_answer, warm_up
from rag.questions import TYPE_LABELS, Question, load_questions
from rag.ui import (
    evidence_badge,
    get_index,
    methods_help,
    models_line,
    page_header,
    show_sources,
)

MAX_METHODS = 6
TEST, OWN = "Use a test question", "Write my own"
st.session_state.setdefault("comparison", None)


def card_details(result, question: Question | None, docs: list) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        evidence_badge(question, result.sources, docs)
        st.badge(f"{result.seconds:.1f} s", icon=":material/timer:", color="gray")
        if result.truncated:
            st.badge(
                "Cut at the length limit", icon=":material/content_cut:", color="orange"
            )
    show_sources(result.sources, question, docs)
    with st.expander("How this answer was made", icon=":material/account_tree:"):
        if result.queries:
            st.markdown("**Search phrases**")
            for q in [result.question, *result.queries]:
                st.markdown(f"- {q}")
        st.table(
            {name: f"{seconds:.2f} s" for name, seconds in result.steps},
            border="horizontal",
            alt="Time spent on each step",
        )


page_header(
    "Compare methods",
    f"Ask one question and see how different retrieval methods answer it. {models_line()}",
)

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    with left:
        corpus_key = st.segmented_control(
            "Documents",
            list(CORPORA),
            format_func=lambda k: CORPORA[k].label,
            default="honda",
            required=True,
            key="compare_corpus",
            persist_state="session",
        )
        index = get_index(corpus_key)
        if index is None:
            st.stop()
        source = st.segmented_control(
            "Question",
            [TEST, OWN],
            default=TEST,
            required=True,
            key="compare_source",
            persist_state="session",
            help="Test questions have a known answer, so you can see whether the right passage was found.",
        )
        picked: Question | None = None
        if source == TEST:
            options = {
                q.id: q
                for q in load_questions(CORPORA[corpus_key])
                if q.review != "ret"
            }
            qid = st.selectbox(
                "Test question",
                list(options),
                format_func=lambda i: f"{options[i].question}  ({TYPE_LABELS[options[i].type]})",
                key=f"compare_question_{corpus_key}",
                persist_state="session",
                label_visibility="collapsed",
            )
            picked = options[qid]
            text = picked.question
            st.markdown(text)  # liste uzun soruları kısaltır
        else:
            text = st.text_area(
                "Your question",
                placeholder={
                    "honda": "Example: Lastik tamir kitini kullandıktan sonra ne yapmalıyım?",
                    "guidebooks": "Example: How do I pair my Sony headphones with a second phone?",
                }[corpus_key],
                height=100,
                key="compare_text",
                persist_state="session",
                label_visibility="collapsed",
            )
    with right:
        methods = st.pills(
            f"Methods (up to {MAX_METHODS})",
            list(METHODS),
            selection_mode="multi",
            format_func=lambda k: METHODS[k].label,
            default=["naive", "parent", "rerank"],
            key="compare_methods",
            persist_state="session",
            wrap=True,
        )
        methods_help()
        problem = None
        if not methods:
            problem = "Pick at least one method."
        elif len(methods) > MAX_METHODS:
            problem = (
                f"Pick at most {MAX_METHODS} methods; {len(methods)} are selected."
            )
        elif not text.strip():
            problem = "Write a question first."
        run = st.button(
            "Compare",
            type="primary",
            icon=":material/play_arrow:",
            disabled=problem is not None and source == TEST,
            width="stretch",
        )
        # Yazı alanı ancak odak çıkınca gönderilir; boş soru uyarısı bu yüzden tıklayınca çıkar.
        if problem and (run or not 0 < len(methods) <= MAX_METHODS):
            st.caption(f":material/info: {problem}")
        if problem:
            run = False

if run:
    question = text.strip()
    comparison = {
        "question": question,
        "picked": picked,
        "docs": index.docs,
        "results": {},
        "errors": {},
    }
    # Yükleme süresi ilk yöntemin süresine eklenmesin.
    try:
        with st.spinner("Loading the models. The first run can take up to a minute…"):
            warm_up(methods)
    except Exception as e:
        st.error(
            f"{e}\n\nCheck that Ollama is running and that `ollama list` shows the models above.",
            title="The models could not be loaded",
        )
        st.stop()
    # Baştan kaydedilir: çalışma yarıda kesilirse biten kartlar kaybolmaz.
    st.session_state.comparison = comparison
else:
    comparison = st.session_state.comparison

finished = {**comparison["results"], **comparison["errors"]} if comparison else {}
if not run and not finished:
    st.caption("Answers appear here, one card per method.")
    st.stop()

st.subheader(comparison["question"])
if comparison["picked"]:
    q = comparison["picked"]
    with st.container(border=True):
        st.caption("Expected answer")
        st.text(
            q.answer
            if q.answerable
            else "The documents do not contain the answer. The right reply is “not found”."
        )

keys = [m for m in METHODS if m in (methods if run else finished)]
cards = [
    column.card(METHODS[key].label, caption=METHODS[key].summary)
    # for column, key in zip(st.columns(len(keys)), keys)
    for column, key in zip(
        [c for _ in range(0, len(keys), 3) for c in st.columns(3)], keys
    )
]
slots = [card.skeleton(height=160) for card in cards] if run else [None] * len(keys)
# Tek ekran kartı olduğu için yöntemler sırayla çalışır; bekleyen kartlar iskelet gösterir.
for card, slot, key in zip(cards, slots, keys):
    with card:
        if run:
            method = METHODS[key]
            with slot.container():
                try:
                    with st.spinner("Searching the documents…"):
                        retrieval = method.retrieve(index, question)
                    result = new_answer(method, question, retrieval)
                    st.write_stream(
                        stream_answer(index, method, question, retrieval, result)
                    )
                except Exception as e:
                    comparison["errors"][key] = str(e)
                    st.error(str(e), title="No answer")
                    continue
            comparison["results"][key] = result
        elif key in comparison["errors"]:
            st.error(comparison["errors"][key], title="No answer")
            continue
        else:
            result = comparison["results"][key]
            st.markdown(result.text)
        card_details(result, comparison["picked"], comparison["docs"])
