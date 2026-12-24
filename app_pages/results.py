import pandas as pd
import streamlit as st

from rag.config import CORPORA
from rag.methods import METHODS, Source
from rag.questions import TYPE_LABELS, load_questions
from rag.results import (
    answers_path,
    coverage_gain,
    has_review,
    list_runs,
    load_frame,
    reviewed_path,
    scores_path,
)
from rag.ui import get_index, methods_help, page_header, show_sources, verdict_badge

ACCENT, MUTED = "#338ced", "#8a929c"  # iki temada da okunur
DARK = st.context.theme.type == "dark"
SURFACE, INK = ("#14161a", "#eceff3") if DARK else ("#ffffff", "#1a1d21")
# Tek renk, açıktan koyuya; en koyu adımda bile hücre yazısı okunur kalır.
HEAT = ["#1b2430", "#16355c", "#1757ac"] if DARK else ["#f0f6fe", "#b6d5f8", "#6aabf1"]

page_header(
    "Test results",
    "Every method answered the same questions with the same model. Only the retrieval step differs.",
)

runs = list_runs()
if not runs:
    st.info(
        "Run `uv run python -m eval.run` in a terminal, then `uv run python -m eval.judge`.",
        title="No test results yet",
    )
    st.stop()


@st.cache_data(show_spinner="Reading the results…", max_entries=8)
def load_results(
    run: str, key: str, reviewed: bool, version: tuple, _docs: list
) -> pd.DataFrame:
    corpus = CORPORA[key]
    return load_frame(run, corpus, load_questions(corpus), _docs, reviewed)


def file_version(run: str, key: str) -> tuple:
    corpus = CORPORA[key]
    paths = [
        answers_path(run, corpus),
        scores_path(run, corpus),
        reviewed_path(run, corpus),
        corpus.questions,
        corpus.review,
    ]
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)


# ---------------------------------------------------------------- filtreler
with st.container(horizontal=True, vertical_alignment="bottom"):
    run = runs[0]
    if len(runs) > 1:
        run = st.selectbox(
            "Test run", runs, width=200, key="results_run", persist_state="session"
        )
    scope = st.segmented_control(
        "Documents",
        ["all", *CORPORA],
        format_func=lambda k: "All" if k == "all" else CORPORA[k].label,
        default="all",
        required=True,
        key="results_scope",
        persist_state="session",
    )
    scoring = "Local model"
    if has_review(run):
        scoring = st.segmented_control(
            "Scored by",
            ["Independent review", "Local model"],
            default="Independent review",
            required=True,
            key="results_scoring",
            persist_state="session",
            help=(
                "The local judge (qwen3-vl 8B) accepts some facts that an answer does not contain. "
                "In the independent review, two Claude agents checked every expected fact in every "
                "answer without seeing the method or the local score. They agreed on 99% of them."
            ),
        )

frames, indexes = [], {}
for key in CORPORA if scope == "all" else [scope]:
    index = get_index(key)
    if index is None:
        st.stop()
    indexes[key] = index
    frame = load_results(
        run, key, scoring == "Independent review", file_version(run, key), index.docs
    )
    if not frame.empty:
        frames.append(frame)
if not frames:
    st.info("There are no answers for these documents yet.")
    st.stop()

df = pd.concat(frames, ignore_index=True)
df["key"] = df["corpus"] + ":" + df["id"]
df["ok"] = (df["answerable"] & (df["verdict"] == "dogru")) | (
    ~df["answerable"] & (df["verdict"] == "bilgi_yok")
)
order = [m for m in METHODS if m in set(df["method"])]
judged = df[df["verdict"].notna()]
answerable, unanswerable = judged[judged["answerable"]], judged[~judged["answerable"]]

counts = df.groupby("method")["key"].nunique()
if counts.nunique() > 1 or len(judged) < len(df):
    st.warning(
        f"{len(judged)} of {len(df)} answers are scored. Wait for the rest before comparing methods.",
        title="This test is not finished",
    )


# ---------------------------------------------------------------- özet
def percent(values: pd.Series) -> float | None:
    values = values.dropna()
    return 100 * values.astype(float).mean() if len(values) else None


rows = []
for m in order:
    a, u = (
        answerable[answerable["method"] == m],
        unanswerable[unanswerable["method"] == m],
    )
    everything = df[df["method"] == m]
    rows.append(
        {
            "Method": METHODS[m].label,
            "Facts covered": percent(a["coverage"]),
            "Fully correct": percent(a["ok"]),
            "Evidence retrieved": percent(everything["complete"]),
            "Made-up answers": percent(u["verdict"] != "bilgi_yok"),
            "Typical time": everything["seconds"].median(),
        }
    )

st.header("How the methods compare")
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        f"{answerable['key'].nunique()} questions with an answer in the documents, "
        f"{unanswerable['key'].nunique()} without one."
    )
    methods_help()


def progress(help_text: str):
    return st.column_config.ProgressColumn(
        min_value=0, max_value=100, format="%.0f%%", help=help_text
    )


st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    height="content",
    placeholder="–",
    column_config={
        "Facts covered": progress(
            "Average share of the expected facts that the answer contains. The fairest single score, "
            "because partly correct answers count partly."
        ),
        "Fully correct": progress("Share of answers that contain every expected fact."),
        "Evidence retrieved": st.column_config.NumberColumn(
            format="%.0f%%",
            help="How often the passages sent to the model contained everything needed to answer.",
        ),
        "Made-up answers": st.column_config.NumberColumn(
            format="%.0f%%",
            help="How often the method answered a question whose answer is not in the documents. Lower is better.",
        ),
        "Typical time": st.column_config.NumberColumn(
            format="%.1f s",
            help="Median time per question, retrieval and writing together.",
        ),
    },
    alt="Scores and typical time for each method",
)

# ---------------------------------------------------------------- fark gerçek mi
gain = coverage_gain(judged)
grid = st.grid(2, min_column_width=460, gap="large")  # dar ekranda alt alta
left, right = grid.cell(), grid.cell()
if not gain.empty:
    gain["label"] = [METHODS[m].label for m in gain["method"]]
    gain["clear"] = (gain["low"] > 0) | (gain["high"] < 0)
    gain = gain.set_index("method").reindex(
        [m for m in reversed(order) if m in set(gain["method"])]
    )
    better = [r.label for r in gain.itertuples() if r.clear and r.gain > 0]
    worse = [r.label for r in gain.itertuples() if r.clear and r.gain < 0]
    with left:
        st.header("Is the gain real?")
        if better:
            takeaway = (
                f"**{' and '.join(better)}** cover{'s' if len(better) == 1 else ''} more facts "
                "than Naive, and the whole 95% range is above zero."
            )
        else:
            takeaway = "No method is reliably better than Naive on these questions."
        if worse:
            takeaway += f" **{' and '.join(worse)}** cover{'s' if len(worse) == 1 else ''} fewer."
        st.markdown(takeaway)
        chart = gain.reset_index()[["label", "gain", "low", "high", "clear"]].round(1)
        span = chart["high"] - chart["low"]
        chart["clear range"] = span.where(chart["clear"], 0)
        chart["unclear range"] = span.where(~chart["clear"], 0)
        bar = {
            "type": "bar",
            "stack": "range",
            "stackStrategy": "all",
            "barWidth": 8,
            "tooltip": {"show": False},
        }
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "grid": {
                    "left": 8,
                    "right": 24,
                    "top": 8,
                    "bottom": 32,
                    "containLabel": True,
                },
                "dataset": {"source": chart},
                "xAxis": {
                    "type": "value",
                    "name": "Difference from Naive, points",
                    "nameLocation": "middle",
                    "nameGap": 28,
                },
                "yAxis": {"type": "category", "axisTick": {"show": False}},
                "series": [
                    {
                        **bar,
                        "encode": {"x": "low", "y": "label"},
                        "itemStyle": {"color": "transparent"},
                    },
                    {
                        **bar,
                        "encode": {"x": "clear range", "y": "label"},
                        "itemStyle": {"color": ACCENT, "borderRadius": 4},
                    },
                    {
                        **bar,
                        "encode": {"x": "unclear range", "y": "label"},
                        "itemStyle": {"color": MUTED, "borderRadius": 4},
                    },
                    {
                        "type": "scatter",
                        "symbolSize": 14,
                        "encode": {
                            "x": "gain",
                            "y": "label",
                            "tooltip": ["gain", "low", "high"],
                        },
                        "itemStyle": {
                            "color": ACCENT,
                            "borderColor": SURFACE,
                            "borderWidth": 2,
                        },
                        "markLine": {
                            "symbol": "none",
                            "label": {"show": False},
                            "data": [{"xAxis": 0}],
                        },
                    },
                ],
            },
            height=260,
            key="results_gain",
            alt="Difference in facts covered compared with Naive, with 95% ranges. "
            + takeaway.replace("**", ""),
        )
        st.caption(
            "Dots show the measured difference, bars the range it could plausibly lie in (95%). "
            "A gray bar crosses zero: the difference may be chance."
        )

# ---------------------------------------------------------------- soru türleri
with right:
    st.header("Which questions suit which method?")
    st.caption(
        "Facts covered, by question type. Small groups: treat differences as hints."
    )
    types = [t for t in TYPE_LABELS if t in set(answerable["type"])]
    sizes = answerable.groupby("type")["key"].nunique()
    cells = (
        answerable[answerable["method"] != "none"]
        .assign(coverage=lambda d: d["coverage"].astype(float))
        .groupby(["type", "method"], as_index=False)["coverage"]
        .mean()
    )
    if not cells.empty:
        names = {t: f"{TYPE_LABELS[t]} ({sizes[t]})" for t in types}
        columns = [METHODS[m].label for m in order if m != "none"]
        heat = pd.DataFrame(
            {
                "Method": [METHODS[m].label for m in cells["method"]],
                "Question type": [names[t] for t in cells["type"]],
                "Facts covered": (100 * cells["coverage"]).round(0),
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"valueFormatter": "%.0f%%"},
                "grid": {
                    "left": 8,
                    "right": 8,
                    "top": 44,
                    "bottom": 8,
                    "containLabel": True,
                },
                "dataset": {"source": heat},
                "xAxis": {
                    "type": "category",
                    "data": columns,
                    "position": "top",
                    "axisTick": {"show": False},
                    "axisLine": {"show": False},
                    "axisLabel": {"interval": 0, "width": 76, "overflow": "break"},
                },
                "yAxis": {
                    "type": "category",
                    "data": [names[t] for t in reversed(types)],
                    "axisTick": {"show": False},
                    "axisLine": {"show": False},
                },
                "visualMap": {
                    "min": 40,
                    "max": 100,
                    "show": False,
                    "dimension": 2,
                    "inRange": {"color": HEAT},
                },
                "series": [
                    {
                        "type": "heatmap",
                        "encode": {
                            "x": "Method",
                            "y": "Question type",
                            "value": "Facts covered",
                        },
                        "label": {"show": True, "formatter": "%.0f%%", "color": INK},
                        "itemStyle": {"borderWidth": 2, "borderColor": SURFACE},
                    }
                ],
            },
            height=72 + 40 * len(types),
            key="results_types",
            alt="Share of facts covered for each method and question type",
        )

# ---------------------------------------------------------------- tek tek cevaplar
st.header("Look at the answers")
SHOW = {
    "all": "All questions",
    "split": "Methods disagree",
    "failed": "Every retrieval method failed",
}
with_rag = judged[judged["method"] != "none"].groupby("key")["ok"].agg(["any", "all"])
pools = {
    "all": list(dict.fromkeys(df["key"])),
    "split": list(with_rag.index[with_rag["any"] & ~with_rag["all"]]),
    "failed": list(with_rag.index[~with_rag["any"]]),
}
show = st.segmented_control(
    "Show",
    list(SHOW),
    format_func=lambda k: f"{SHOW[k]} ({len(pools[k])})",
    default="split" if pools["split"] else "all",
    required=True,
    key="results_show",
    label_visibility="collapsed",
)
if not pools[show]:
    st.caption("No question matches this filter.")
    st.stop()

questions = {
    f"{key}:{q.id}": q for key in indexes for q in load_questions(CORPORA[key])
}
picked = st.selectbox(
    "Question",
    pools[show],
    format_func=lambda k: f"{questions[k].question}  ({TYPE_LABELS[questions[k].type]})",
    key=f"results_question_{show}",
)
q = questions[picked]
with st.container(border=True):
    st.markdown(q.question)
    st.caption("Expected answer")
    st.text(
        q.answer
        if q.answerable
        else "The documents do not contain the answer. The right reply is “not found”."
    )

detail = df[df["key"] == picked].set_index("method")
docs = indexes[picked.split(":", 1)[0]].docs
MARKS = {
    "present": ":green[:material/check:]",
    "missing": ":gray[:material/remove:] Missing:",
    "contradicted": ":red[:material/close:] Contradicted:",
}
with st.grid(3, min_column_width=320):
    for m in [m for m in order if m in detail.index]:
        r = detail.loc[m]
        with st.card(METHODS[m].label, key=f"detail_{m}"):
            with st.container(horizontal=True):
                verdict_badge(r["verdict"], r["answerable"])
                st.badge(f"{r['seconds']:.1f} s", icon=":material/timer:", color="gray")
            st.markdown(r["answer"] or "_Empty answer_")
            if r["facts"]:
                found = sum(status == "present" for _, status in r["facts"])
                with st.expander(
                    f"{found} of {len(r['facts'])} expected facts",
                    icon=":material/checklist:",
                ):
                    for fact, status in r["facts"]:
                        st.markdown(f"{MARKS[status]} {fact}")
            show_sources([Source(**s) for s in r["sources"]], q, docs)
