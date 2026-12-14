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

def run_with_eval_dir(eval_dir, monkeypatch):
    from finvest import config
    monkeypatch.setattr(config, "EVAL_DIR", eval_dir)
    app = AppTest.from_file("../app/streamlit_app.py", default_timeout=600)
    app.run()
    return app


def test_verify_tab_without_sheet_warns_and_creates_nothing(tmp_path, monkeypatch):
    app = run_with_eval_dir(tmp_path, monkeypatch)
    assert not app.exception
    assert any("verification_sheet.csv was not found" in warning.value for warning in app.warning)
    assert not (tmp_path / "verification_sheet.csv").exists()


def test_verify_tab_with_empty_sheet(tmp_path, monkeypatch):
    sheet = tmp_path / "verification_sheet.csv"
    sheet.write_text("id,question,reference_answer,relevant_files,verified (yes/no),correction\n", encoding="utf-8")
    (tmp_path / "queries.json").write_text("[]", encoding="utf-8")
    before = sheet.read_bytes()
    app = run_with_eval_dir(tmp_path, monkeypatch)
    assert not app.exception
    assert any("no rows" in info.value for info in app.info)
    assert sheet.read_bytes() == before
