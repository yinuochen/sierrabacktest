import numpy as np

from backtest import _engine
from backtest.contracts import TICK_SIZE, parse_contract


class LookaheadError(ValueError):
    """The strategy's past signals changed when future bars were removed."""


def _settings(path, point_value, trade_window):
    contract = parse_contract(path)
    if point_value is None:
        if contract is None:
            raise ValueError(f"Cannot tell the point value from {path!r}; pass point_value")
        point_value = contract.point_value
    if trade_window == "active":
        trade_window = contract.active_window() if contract else None
    start, end = trade_window or (None, None)
    return float(point_value), start, end


def _signals(callback, data, n):
    out = np.asarray(callback(data))
    if out.shape != (n,):
        raise ValueError(f"Expected {n} signals, got an array of shape {out.shape}")
    if not np.isin(out, (-1, 0, 1)).all():
        raise ValueError("Signals must be 1, -1 or 0")
    return out.astype(np.int32)


def _check_lookahead(callback, bars, signals, cuts):
    n = len(signals)
    # Bars where the signal changes are where a leak shows up, so test those first.
    # Skip the first quarter: many strategies return nothing until they have enough bars.
    changes = np.flatnonzero(np.diff(signals)) + 1
    changes = changes[changes >= n // 4]
    picks = set(np.linspace(n // 4, n - 2, cuts).astype(int))
    if len(changes):
        picks |= set(changes[np.linspace(0, len(changes) - 1, cuts).astype(int)])
    for last in sorted(p for p in picks if 0 <= p < n - 1):
        k = int(last) + 1
        short = {key: v[:k].copy() for key, v in bars.items() if key != "num_bars"}
        short["num_bars"] = k
        differs = np.flatnonzero(_signals(callback, short, k) != signals[:k])
        if len(differs):
            raise LookaheadError(
                f"Signal at bar {differs[0]} changes when bars after {last} are removed, so the "
                "strategy uses future data (or keeps state between calls)."
            )


def run_backtest(path, interval, callback, commission=5.0, point_value=None, slippage_ticks=1.0,
                 tick_size=TICK_SIZE, trade_window="active", initial_capital=100_000.0,
                 check_lookahead=True):
    """Backtest a strategy that returns one signal per bar.

    A signal is filled at the open of the next bar. commission is per round trip and
    slippage_ticks is charged on every buy and every sell.

    trade_window limits trading to when the contract is the most traded one. Earlier bars
    are still passed to the strategy, so indicators are warmed up. Pass None to trade the
    whole file, or a (start, end) pair in Unix seconds.
    """
    point_value, start, end = _settings(path, point_value, trade_window)

    def wrapped(bars):
        signals = _signals(callback, bars, int(bars["num_bars"]))
        if check_lookahead:
            _check_lookahead(callback, bars, signals, cuts=4)
        return signals.tolist()

    return _engine.run_bars(str(path), interval, wrapped, float(commission), point_value,
                            slippage_ticks * tick_size, float(initial_capital), start, end)


def run_tick_backtest(path, callback, batch_size=100_000, commission=5.0, point_value=None,
                      trade_window="active", initial_capital=100_000.0):
    """Backtest a strategy that returns one signal per tick.

    A signal is filled at the next tick: buys pay the ask, sells receive the bid. The
    strategy sees a whole batch at once and lookahead is not checked, so it must use only
    earlier ticks and give the same signals for any batch_size.
    """
    point_value, start, end = _settings(path, point_value, trade_window)

    def wrapped(ticks):
        return _signals(callback, ticks, int(ticks["num_ticks"])).tolist()

    return _engine.run_ticks(str(path), wrapped, int(batch_size), float(commission), point_value,
                             float(initial_capital), start, end)
