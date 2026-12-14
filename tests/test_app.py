from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_app_runs_for_every_program():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    programs = at.sidebar.selectbox[0].options
    assert len(programs) == 3
    for program in programs:
        at.sidebar.selectbox[0].select(program).run()
        assert not at.exception
        labels = [m.label for m in at.metric]
        assert "SARIMA MAE" in labels and "Baseline MAE" in labels
