from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_home_app_smoke() -> None:
    app = AppTest.from_file(str(Path("app/streamlit_app.py")), default_timeout=20)
    app.run()
    assert not app.exception


def test_main_pages_smoke() -> None:
    for page in sorted(Path("app/pages").glob("*.py")):
        app = AppTest.from_file(str(page), default_timeout=20)
        app.run()
        assert not app.exception, f"{page.name} raised an exception"
