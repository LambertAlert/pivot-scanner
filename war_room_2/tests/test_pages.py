"""Every page renders on demo data without raising, in every regime that changes its content."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Home.py"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "pages").glob("*.py"))


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=300).run()
    assert not at.exception, at.exception[0].value


@pytest.mark.parametrize("regime", ["GOLDILOCKS", "CORRECTION", "CRISIS"])
@pytest.mark.parametrize("page", ["Home.py", "pages/4_Tickers.py"])
def test_regime_what_if(page, regime):
    at = AppTest.from_file(str(ROOT / page), default_timeout=300)
    at.session_state["regime"] = regime
    at.run()
    assert not at.exception, at.exception[0].value


def test_universe_parameters_change_the_screen():
    base = AppTest.from_file(str(ROOT / "pages/0_Universe.py"), default_timeout=300).run()
    assert not base.exception
    tight = AppTest.from_file(str(ROOT / "pages/0_Universe.py"), default_timeout=300)
    tight.session_state["universe_params"] = {"min_rs_rating": 80, "above_sma50": True}
    tight.run()
    assert not tight.exception

    def names(at):
        return int(at.markdown[1].value.split("NAMES")[0].split("·")[-1].strip().replace(",", ""))

    assert names(tight) < names(base)
