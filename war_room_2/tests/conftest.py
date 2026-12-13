import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wr2.data.demo import make_market, make_panel  # noqa: E402
from wr2.features import build_features  # noqa: E402


@pytest.fixture(scope="session")
def panel():
    return make_panel(n_tickers=25, n_days=320)


@pytest.fixture(scope="session")
def feat(panel):
    return build_features(panel)


@pytest.fixture(scope="session")
def market():
    return make_market(n_days=400)
