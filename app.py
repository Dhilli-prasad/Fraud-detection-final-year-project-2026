"""InsureAI multipage Streamlit research application entry point."""

import streamlit as st

from src.dashboard.pages import PAGES

st.set_page_config(page_title="InsureAI", page_icon="🚗", layout="wide")

st.title("InsureAI")
st.caption("Leakage-aware and calibrated machine learning for explainable auto insurance claim fraud risk assessment")

sections = {
    "Investigation": PAGES[:8],
    "Research and system": PAGES[8:],
}
navigation = {
    name: [st.Page(render, title=title, icon=icon) for title, icon, render in pages]
    for name, pages in sections.items()
}
page = st.navigation(navigation, position="sidebar")
page.run()
