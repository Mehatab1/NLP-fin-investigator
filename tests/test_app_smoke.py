"""
Smoke test of the Streamlit app (needs the built index and a GPU; slow).
Run explicitly:  python -m pytest -m slow
"""

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.slow


def test_app_investigates_and_compares():
    app = AppTest.from_file("../app/streamlit_app.py", default_timeout=600)
    app.run()
    assert not app.exception
    app.text_area[0].input("Compare Intel and AMD revenue in fiscal 2023")
    app.button[0].click().run()
    assert not app.exception
    page_text = " ".join(str(element.value) for element in app.markdown)
    assert "Supported facts" in page_text
    app.button[1].click().run()   # Compare strategies
    assert not app.exception
