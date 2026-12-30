# Sierra Backtest

High-performance futures trading backtesting framework. The performance-critical engine (SCID parsing, bar aggregation, position tracking, metrics) is written in Rust and exposed to Python via PyO3. Strategies are written in Python.

## Features

- **Memory-mapped SCID reader** — reads Sierra Chart binary tick data (40 bytes/tick) without loading entire files into RAM
- **Tick-to-bar aggregation** — 1s, 5s, 10s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d intervals
- **Two backtest modes** — bar-based (vectorized, all bars at once) and tick-based (batched, configurable batch size)
- **Position tracking** — state machine (Flat → Long/Short → Flat) with position flipping support
- **Order simulation** — stops, targets, limit entries and session exits on 1-minute bars, replayed tick by tick where it matters (`simulate_orders`)
- **Realistic by default** — next-bar fills, slippage, active contract period only, and a check for strategies that use future bars
- **Metrics** — Sharpe ratio (daily), max drawdown, profit factor, win rate, per-side breakdowns, equity curve
- **Reporting** — console summary and equity/drawdown chart generation

## Prerequisites

- Rust toolchain (stable)
- Python >= 3.10 with a virtual environment
- [maturin](https://github.com/PyO3/maturin) (`pip install maturin`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install maturin numpy matplotlib pytest
maturin develop --release
pytest
```

## Usage

### Running example strategies

```bash
python python/examples/sma_crossover.py
python python/examples/tick_momentum.py
```

### Writing a bar-based strategy

Subclass `Strategy` and implement `on_bars`. Receive a dict of numpy arrays (OHLCV + volume split), return an int32 signal array where `1` = long, `-1` = short, `0` = flat.

```python
from backtest import run_backtest, print_report, plot_equity, Strategy
import numpy as np

class MyStrategy(Strategy):
    def on_bars(self, bars):
        close = np.array(bars["close"])
        n = int(bars["num_bars"])
        signals = np.zeros(n, dtype=np.int32)
        # ... strategy logic ...
        return signals.tolist()

results = run_backtest("data/ESU24_FUT_CME.scid", "5m", MyStrategy().on_bars)
print_report(results)
plot_equity(results, title="My Strategy")
```

### Writing a tick-based strategy

Implement `on_ticks` instead. Tick batches include `price`, `bid`, `ask`, `volume`, `bid_volume`, `ask_volume`, and `timestamp` arrays.

```python
from backtest import run_tick_backtest, print_report, Strategy
import numpy as np

class MyTickStrategy(Strategy):
    def on_bars(self, bars):
        raise NotImplementedError

    def on_ticks(self, ticks):
        n = int(ticks["num_ticks"])
        signals = np.zeros(n, dtype=np.int32)
        # ... strategy logic ...
        return signals.tolist()

results = run_tick_backtest("data/ESU24_FUT_CME.scid", MyTickStrategy().on_ticks, batch_size=100_000)
print_report(results)
```

### Loading data without backtesting

```python
from backtest import load_scid, load_bars

ticks = load_scid("data/ESU24_FUT_CME.scid")       # raw tick data
bars  = load_bars("data/ESU24_FUT_CME.scid", "1m")  # aggregated bars
```

## API Reference

| Function | Description |
|---|---|
| `run_backtest(path, interval, callback, commission=5.0, point_value=None, slippage_ticks=1.0, trade_window="active", check_lookahead=True)` | Run bar-based backtest |
| `run_tick_backtest(path, callback, batch_size=100000, commission=5.0, point_value=None, trade_window="active")` | Run tick-based backtest |
| `simulate_orders(...)` | Simulate market, limit and breakout (trigger) orders with stops and targets on 1-minute bars. Pass `ticks=path` to settle fills from the ticks in the same `.scid` file |
| `load_scid(path)` | Load raw ticks as dict of numpy arrays |
| `load_bars(path, interval, start=None, end=None)` | Load aggregated bars as dict of numpy arrays |
| `print_report(results)` | Print formatted results to console |
| `plot_equity(results, title, save_path)` | Save equity curve + drawdown chart |

### Backtest results dict

| Key | Type | Description |
|---|---|---|
| `total_pnl` | float | Total profit and loss |
| `num_trades` | int | Total number of round-trip trades |
| `win_rate` | float | Fraction of winning trades |
| `profit_factor` | float | Gross profit / gross loss |
| `sharpe_ratio` | float | Annualized from daily profit |
| `max_drawdown` | float | Largest peak-to-trough decline ($), including open losses within bars |
| `max_drawdown_pct` | float | The same, as a share of `initial_capital` plus profit at the peak |
| `equity_curve` | numpy array | Cumulative P&L per bar/tick in the trade window |
| `trades` | list[dict] | Individual trades with entry/exit times, prices, side, P&L |

## Project Structure

```
src/
  lib.rs         PyO3 module — exposes functions to Python
  scid.rs        Memory-mapped SCID binary file reader
  bar.rs         Tick-to-bar aggregation
  engine.rs      Backtest execution (bar and tick modes)
  position.rs    Position state machine and trade recording
  simulate.rs    Order simulation with stops, targets and session exits
  calendar.rs    Eastern time and session boundaries
  metrics.rs     Performance metrics computation
python/
  backtest/
    __init__.py  Public API
    runner.py    Defaults and lookahead check
    contracts.py Point values and active contract dates
    strategy.py  Abstract Strategy base class
    report.py    Console reporting and chart generation
  examples/
    sma_crossover.py      SMA crossover on 5m bars
    tick_momentum.py       Volume imbalance on raw ticks
data/                      SCID files from Sierra Chart (not included)
```

## Conventions

- **Fills**: bar signals fill at the next bar's open. Tick signals fill at the next tick, buying at the ask and selling at the bid
- **Point values**: taken from the file name (ES = 50.0, NQ = 20.0) unless `point_value` is passed
- **Commission**: specified per round-trip trade, default $5
- **Slippage**: 1 tick on every buy and sell by default (bar mode)
- **Trade window**: only while the contract is the most traded one. Pass `trade_window=None` to use the whole file
- **4h and 1d bars**: start at the 18:00 Eastern session open
- **SCID prices**: stored as integers x100, converted to float on read
- **Timestamps**: Unix microseconds internally, Unix seconds in Python
