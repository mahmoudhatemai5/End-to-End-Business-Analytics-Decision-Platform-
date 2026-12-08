"""Apply the Olist visual theme without editing the app's own code.

Imported from the top of ``streamlit_app_all_problems.py``, right after the module docstring.
Streamlit requires ``st.set_page_config`` to be the first Streamlit command,
so the theme cannot be injected before it. This module wraps that call and
injects the theme immediately after the app makes it.

Appearance only: no model, input, artifact or result is touched.
"""
import streamlit as st

from ui_theme import apply_theme

if not getattr(st.set_page_config, "_olist_theme_installed", False):
    _set_page_config = st.set_page_config

    def _set_page_config_then_theme(*args, **kwargs):
        result = _set_page_config(*args, **kwargs)
        apply_theme()
        return result

    _set_page_config_then_theme._olist_theme_installed = True
    st.set_page_config = _set_page_config_then_theme
