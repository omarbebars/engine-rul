"""Demo smoke test: runs only where the saved models exist (not in CI, models are not in git)."""

import pytest

from engine_rul import ROOT

pytest.importorskip("streamlit")
if not (ROOT / "models" / "FD001_xgboost.joblib").exists():
    pytest.skip("no saved models", allow_module_level=True)


def test_demo_runs_on_every_subset():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        at.selectbox[0].set_value(subset).run()
        at.selectbox[1].set_value(at.selectbox[1].options[0]).run()
        assert not at.exception
        assert [m.label for m in at.metric][0] == "Predicted remaining life"
