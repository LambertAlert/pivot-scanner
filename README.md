# Pivot Scanner: War Room

A Streamlit dashboard for swing and intraday trading, fed by a set of screeners
that GitHub Actions runs on a schedule. Each run writes fresh results to `data/`
and `pivot_data.db` and commits them back to `main`, so the dashboard always
reads the latest data straight from the repo.

## Dashboard tabs

`dashboard.py` is the War Room itself:

| Tab | What it shows |
| --- | --- |
| Macro Command | Market regime, VIX, macro indicators and sector rotation |
| Index Read | Rule-based technical structure for the major indices and sector ETFs |
| Theme Tracker | ETF theme rankings by relative strength against SPY |
| Speculative Themes | The speculative theme universe and its leaders |
| Active Triggers | Today's 30/65-minute intraday pivot alerts |
| Daily Watchlist | Conviction-tiered setups with a near-resistance filter |
| Setups Radar | Scored setups that are close to triggering |
| Weekly Screen | Stage analysis from the weekly screener |
| Trigger History | Past triggers, from the SQLite history |
| Volume Log | Weekly volume surges and climax events |
| Alpha Signals | WorldQuant "101 Formulaic Alphas" features |

## Run it locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

The dashboard only reads committed data, so it needs no API keys.

## The data pipeline

`.github/workflows/pipeline.yml` runs four jobs (times in UTC, weekdays unless noted):

| Job | When | Scripts |
| --- | --- | --- |
| Weekly | Mon 05:00 | `weekly_screener.py` |
| Daily | 21:30 | `daily_screener.py`, `alpha_features.py`, `radar_prep.py`, `volume_surge_prep.py`, `tactical_macro_prep.py`, `speculative_theme_prep.py` |
| Macro + Theme | 22:15 | `macro_prep.py`, `theme_prep.py`, `index_read_prep.py` |
| Intraday | :01 and :31 past each hour, 14:01 to 21:31 | `pivot_scanner.py`, `radar_prep.py` |

Any job can also be started by hand from the Actions tab (Run workflow, then pick a job).

Each job ends by committing `data/` and `pivot_data.db` with a `[ci skip] data update [job]`
message. If that commit or push fails, the job fails, so a red run in Actions means the
data did not land.

### Secrets

Set these under Settings, Secrets and variables, Actions:

- `GH_PAT`: a token that can push to `main`
- `FRED_API_KEY`: for the macro scripts
- `POLYGON_API_KEY`: optional, used where Polygon data is available

To run a prep script locally, export the same keys as environment variables first.

## Layout

- `dashboard.py`: the Streamlit app
- `data_layer.py`, `tactical_data_layer.py`: read and write `data/` and `pivot_data.db`
- `macro_view.py`, `speculative_themes.py`, `themes.py`, `alpha_signals.py`: dashboard sections
- `*_screener.py`, `*_prep.py`, `pivot_scanner.py`, `alpha_features.py`, `narrative_regime_model.py`: pipeline scripts
- `sector_themes.csv`, `watchlist_input.csv`: input universes
- `data/`, `pivot_data.db`: pipeline output, committed on purpose
