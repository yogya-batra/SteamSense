"""Shared page-header component for SteamSense dashboard pages.

Replaces the near-duplicate inline eyebrow/title/subtitle markup that used
to be repeated inline across app.py and every pages/*.py file.
"""

import streamlit as st


def render_page_header(eyebrow: str, title: str, subtitle: str, hero: bool = False) -> None:
    """Render the standard eyebrow / title / subtitle header block.

    Args:
        eyebrow: Short mono-caps label above the title (e.g. "Sentiment Intelligence").
        title: Main page heading.
        subtitle: One-line supporting description below the title.
        hero: If True (Home only), render the title at command-center scale.
    """
    title_style = "font-size: 2.1rem;" if hero else ""
    st.markdown(
        f"""
        <div class="page-title-row" style="padding: 4px 0 16px 0;">
            <div class="page-eyebrow">{eyebrow}</div>
            <h1 style="{title_style}">{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
