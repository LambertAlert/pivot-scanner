"""Shared constants: palette, signal-family metadata and the regime playbook.

Thresholds here are the study guide's starting points (Part III). Calibrate them
on real history before trusting them.
"""

from __future__ import annotations

# ── Palette (War Room: amber and copper on obsidian) ─────────────────────────
BG = "#09090e"
PANEL = "#111118"
TILE = "#16161f"
BORDER = "#24242e"
TEXT = "#e8e6e3"
MUTED = "#9a96a0"
AMBER = "#f5a524"
COPPER = "#c8733a"
LONG = "#57c4a6"
SHORT = "#ef7d62"
GREY = "#6b6474"

REGIME_COLORS = {
    "GOLDILOCKS": "#57c4a6",
    "MELT_UP": "#f5a524",
    "CHOP": "#6b6474",
    "CORRECTION": "#d08a5a",
    "CRISIS": "#ef7d62",
    "REBOUND": "#7fb3e0",
}

# ── Signal families (Part II), ordered fastest to slowest ────────────────────
# lead windows are in trading days; values come from the cited papers' designs
FAMILIES = {
    "F": {"name": "Microstructure", "horizon": "minutes to 1 day", "lead": (0.003, 0.15)},
    "G": {"name": "Gaps and events", "horizon": "intraday to 3 months", "lead": (0.05, 252)},
    "E": {"name": "Formulaic alphas", "horizon": "about 1 to 6 days", "lead": (0.6, 6.4)},
    "B": {"name": "Reversal", "horizon": "1 day to 1 month", "lead": (1, 21)},
    "C": {"name": "Volume and liquidity", "horizon": "1 day to 1 month", "lead": (1, 100)},
    "D": {"name": "Volatility and compression", "horizon": "1 day to 1 month", "lead": (1, 21)},
    "A": {"name": "Momentum and trend", "horizon": "1 to 12 months", "lead": (21, 252)},
    "H": {"name": "Patterns and rules", "horizon": "days to months", "lead": (1, 63)},
    "X": {"name": "Cross-asset lead-lag", "horizon": "minutes to 2 months", "lead": (1, 42)},
}

# ── Regime playbook (Part III) ───────────────────────────────────────────────
REGIMES = ["GOLDILOCKS", "MELT_UP", "CHOP", "CORRECTION", "CRISIS", "REBOUND"]

PLAYBOOK = {
    "GOLDILOCKS": {
        "label": "Goldilocks", "size": 1.0, "grade_cap": "HOME_RUN", "side": "long",
        "allowed": ["Breakout", "EP", "Pullback"],
        "posture": "BUY_RIP", "entry_mode": "CONTINUATION",
        "entry": "Pivot break on RVOL >= 1.5x, close in top 30% (#101 > 0.4)",
        "stop": "Pivot-day low or 1x Yang-Zhang range; max 7% to 8%",
        "exit": "Trim 1/3 at grade target, stop to breakeven, trail 10 EMA then 21 EMA",
        "time_stop": "Bursts 3 to 5 sessions; runners 20 to 60",
        "avoid": "Shorting strength; fading leaders",
    },
    "MELT_UP": {
        "label": "Melt-up", "size": 0.75, "grade_cap": "TRIPLE", "side": "long",
        "allowed": ["Pullback", "EP", "Breakout"],
        "posture": "BUY_RIP", "entry_mode": "CONTINUATION",
        "entry": "Reversal bar off the 10 EMA; nothing more than 3x range above the 21 EMA",
        "stop": "Pullback low, tight",
        "exit": "Trim half on climax bars or +2R to +3R; trail 5 or 10 EMA",
        "time_stop": "3 sessions without a new high",
        "avoid": "Shorting leaders early; adding on climax days",
    },
    "CHOP": {
        "label": "Chop", "size": 0.625, "grade_cap": "SINGLE", "side": "both",
        "allowed": ["Mean reversion", "Range short"],
        "posture": "NEUTRAL", "entry_mode": "TIGHT_MA",
        "entry": "IBS < 0.2 or RSI(2) < 10 at support; mirror for shorts",
        "stop": "Beyond the range edge or 1.5x range",
        "exit": "Range midpoint or 20-day mean",
        "time_stop": "About two half-lives, 3 to 5 sessions",
        "avoid": "First-day breakouts",
    },
    "CORRECTION": {
        "label": "Correction", "size": 0.5, "grade_cap": "DOUBLE", "side": "short",
        "allowed": ["Failed bounce", "Breakdown"],
        "posture": "NEUTRAL", "entry_mode": "TIGHT_MA",
        "entry": "Rally into a falling 21 or 50 EMA on light volume, close in bottom third",
        "stop": "Above the bounce high; smaller size, not wider stops",
        "exit": "Cover 1/3 to 1/2 into flushes; trail 10 EMA",
        "time_stop": "3 to 10 sessions",
        "avoid": "Buying breakouts; shorting capitulation",
    },
    "CRISIS": {
        "label": "Crisis", "size": 0.25, "grade_cap": "SINGLE", "side": "flat",
        "allowed": ["Index bounce"],
        "posture": "AVOID", "entry_mode": "CASH",
        "entry": "3x range below the 10 EMA, RSI(2) < 5, capitulation volume",
        "stop": "Below the capitulation low",
        "exit": "5 or 10 EMA, or the first strong up day",
        "time_stop": "1 to 3 sessions",
        "avoid": "Momentum longs; breakouts; new shorts after capitulation",
    },
    "REBOUND": {
        "label": "Rebound", "size": 0.5, "grade_cap": "DOUBLE", "side": "long",
        "allowed": ["50-day reclaim", "EP"],
        "posture": "BUY_DIP", "entry_mode": "ANTICIPATION_ONLY",
        "entry": "Close above the 50-day on RVOL >= 1.5x after a confirmed up day",
        "stop": "Reclaim-day low",
        "exit": "Trim 1/3 at +2R; trail 21 EMA",
        "time_stop": "10 sessions",
        "avoid": "Shorting past losers; 12-1 momentum ranks",
    },
}

GRADES = ["SINGLE", "DOUBLE", "TRIPLE", "HOME_RUN"]
