from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Home", "Forecast", "Consumption History", "Model Insights", "About the Dataset", "About the Model"]


def _forecast_page() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Forecast").run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception


def test_forecast_flow_shows_forecast_and_disclaimer():
    at = _forecast_page()
    for widget, value in zip(at.number_input, [120.0, 135.0, 150.0]):
        widget.set_value(value)
    at.button[0].click().run()
    assert not at.exception and not at.error
    labels = {m.label: m.value for m in at.metric}
    assert any(k.startswith("Forecast for") for k in labels)
    assert any("not" in i.value and "electricity bill" in i.value for i in at.info)


def test_incomplete_input_shows_clear_error_and_no_forecast():
    at = _forecast_page()
    at.number_input[0].set_value(100.0)
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["Please enter consumption for the last 3 months."]
    assert not at.metric
