"""RAG yöntemlerini karşılaştırma arayüzü: `uv run streamlit run app.py`"""

import streamlit as st

st.set_page_config(page_icon=":material/compare_arrows:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/compare.py",
            title="Compare methods",
            icon=":material/compare_arrows:",
            help="Ask one question and see how up to six methods answer it, side by side.",
            default=True,
        ),
        st.Page(
            "app_pages/results.py",
            title="Test results",
            icon=":material/bar_chart:",
            help="Scores of all six methods on the full question set, with every answer to inspect.",
        ),
        st.Page(
            "app_pages/documents.py",
            title="Documents",
            icon=":material/description:",
            help="The indexed documents and the settings that stay the same for every method.",
        ),
    ],
    position="top",
)
page.run()
