from pathlib import Path
import pytest


def test_streamlit_pages_render(seeded):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20).run()
    assert not app.exception
    pages = list(app.sidebar.radio[0].options)
    for page in pages[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
