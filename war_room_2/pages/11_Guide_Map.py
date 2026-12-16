import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import ui  # noqa: E402

ui.setup_page("Guide map", "Where each section of the study guide lives in the code and on the dashboard.")

MAP = [
    ("I", "How to use: tags and lead/lag legend", "Signals", "Feature catalogue", "wr2.features.families.FEATURE_META"),
    ("I", "Quant signal pipeline", "Pipeline", "Stages", "wr2.state"),
    ("I", "Lead/lag horizon map", "Signals", "Lead/lag horizon map", "wr2.config.FAMILIES"),
    ("I", "Indicator lag", "Signals", "Indicator lag", "wr2.features.transforms"),
    ("I", "Foundations: log returns, ranks", "Signals", "Feature catalogue", "wr2.features.transforms"),
    ("I", "Scaling diagnostics", "Signals / Tickers", "Growth types and Hurst", "wr2.scaling"),
    ("II", "A. Momentum and trend", "Signals / Tickers", "Catalogue, contributions", "wr2.features.families.momentum"),
    ("II", "B. Reversal", "Signals", "IC decay", "wr2.features.families.reversal"),
    ("II", "C. Volume and liquidity", "Signals", "Catalogue", "wr2.features.families.volume"),
    ("II", "D. Volatility and compression", "Signals / Options", "Catalogue, vol cone", "wr2.features.families.volatility"),
    ("II", "E. Formulaic alphas", "Signals", "Catalogue", "wr2.features.families.formulaic"),
    ("II", "F. Microstructure", "Signals", "Catalogue", "wr2.features.families.microstructure"),
    ("II", "G. Gaps and events", "Home", "Setup board (EP)", "wr2.features.families.events"),
    ("II", "H. Patterns and rules", "Home", "Setup board", "wr2.features.families.patterns"),
    ("II", "X. Cross-asset lead-lag", "Signals", "Cross-asset leadership", "wr2.features.cross_asset"),
    ("III", "Market view: weight of the evidence", "Market", "Weight of the evidence", "wr2.market.weight_of_evidence"),
    ("III", "Breadth (A/D, McClellan, % above MA, NH-NL, 4% days)", "Market", "Breadth", "wr2.market.breadth"),
    ("III", "Participation, sector rotation, style, stress", "Market", "Sections 2-8", "wr2.market"),
    ("III", "Best improving sectors and sub-sectors", "Rotation", "Sections 1-5", "wr2.rotation.etf_board"),
    ("III", "Industry groups from the universe", "Rotation", "Section 6", "wr2.rotation.industry_board"),
    ("III", "4% breakouts vs breakdowns by sector and industry (Stockbee)", "4% movers", "Sections 1-4", "wr2.movers"),
    ("CMT", "Dow theory", "CMT", "Dow theory", "wr2.market.dow_theory"),
    ("CMT", "Trend and momentum (KST, RSI, MACD)", "CMT", "Trend and momentum", "wr2.market.kst, rsi, macd"),
    ("CMT", "Intermarket (Murphy)", "CMT", "Intermarket", "wr2.market.murphy"),
    ("CMT", "Business cycle (Pring stages)", "CMT", "Business cycle", "wr2.market.pring_stages"),
    ("CMT", "Relative strength (RRG-style)", "CMT / Market", "Relative strength, Sector rotation", "wr2.market.rrg"),
    ("CMT", "Seasonality", "CMT", "Seasonality", "wr2.market.seasonality"),
    ("CMT", "Evidence by topic", "CMT", "Evidence", "wr2.market.CMT_EVIDENCE"),
    ("III", "Measuring the regime", "Regimes", "Detectors", "wr2.regimes.detectors"),
    ("III", "Six regime specs", "Regimes / Home", "Playbook", "wr2.config.PLAYBOOK"),
    ("III", "Transitions", "Regimes", "Transitions", "wr2.regimes.classify"),
    ("III", "Blended size", "Home / Regimes", "Regime strip, odds", "wr2.regimes.blended_size"),
    ("IV", "Binomial worked example", "Options", "Binomial explorer", "wr2.pricing"),
    ("IV", "Volatility scaling and HAR", "Options", "Volatility for a ticker", "wr2.pricing"),
    ("V", "Mapping to the War Room", "Home", "Funnel", "wr2.funnel"),
    ("V", "Universe (replaces the Barchart CSV)", "Universe", "Parameters, screen funnel", "wr2.universe, universe.toml"),
    ("VI", "Labels", "Pipeline", "Triple-barrier labels", "wr2.labels"),
    ("VI", "Validation", "Pipeline / Models", "Folds, gate", "wr2.validation"),
    ("VI", "Model ladder", "Models", "Model ladder", "wr2.models"),
    ("VI", "Experiments", "Models", "Experiment tracker", "docs/experiments/"),
]
st.dataframe(pd.DataFrame(MAP, columns=["part", "section", "page", "panel", "code"]), hide_index=True,
             width="stretch", height=900)

st.subheader("Starred papers")
st.markdown("""
- Kakushadze (2016), *101 Formulaic Alphas*
- Moskowitz, Ooi and Pedersen (2012), *Time series momentum*
- Daniel and Moskowitz (2016), *Momentum crashes*
- Moreira and Muir (2017), *Volatility-managed portfolios*
- Lopez de Prado (2018), *Advances in Financial Machine Learning*
- Gu, Kelly and Xiu (2020), *Empirical asset pricing via machine learning*
""")
