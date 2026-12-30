import datetime as dt

import numpy as np
import pytest

import backtest as bt

EPOCH_US = 2_209_161_600_000_000
REC = np.dtype([("t", "<i8"), ("o", "<f4"), ("h", "<f4"), ("l", "<f4"), ("c", "<f4"),
                ("n", "<u4"), ("v", "<u4"), ("bv", "<u4"), ("av", "<u4")])
HEADER = b"SCID" + np.array([56, 40], "<u4").tobytes() + b"\0" * 44
T0 = dt.datetime(2024, 7, 1, 14, 0, tzinfo=dt.timezone.utc).timestamp()


@pytest.fixture
def scid(tmp_path):
    """Write ticks given as (seconds, price[, bid, ask]) after T0."""
    def write(rows, name="ESU24.scid", tail=b"", t0=T0):
        a = np.zeros(len(rows), REC)
        for i, r in enumerate(rows):
            bid, ask = (r[2], r[3]) if len(r) > 2 else (r[1], r[1])
            a[i] = (int((t0 + r[0]) * 1e6) + EPOCH_US, 0, ask * 100, bid * 100, r[1] * 100, 1, 1, 0, 1)
        path = tmp_path / name
        path.write_bytes(HEADER + a.tobytes() + tail)
        return str(path)
    return write


def always(signals):
    return lambda bars: list(signals)[: int(bars.get("num_bars", bars.get("num_ticks", 0)))]


def bars_file(scid, opens_closes, **kw):
    rows = []
    for i, (o, c) in enumerate(opens_closes):
        rows += [(i * 300, o), (i * 300 + 299, c)]
    return scid(rows, **kw)


FREE = dict(commission=0, slippage_ticks=0)


def test_signal_fills_at_next_open(scid):
    f = bars_file(scid, [(5000, 5010), (5020, 5030), (5040, 5040)])
    t = bt.run_backtest(f, "5m", always([1, 0, 0]), **FREE)["trades"]
    assert [(x["entry_price"], x["exit_price"], x["entry_time"] - T0) for x in t] == [(5020, 5040, 300)]


def test_costs_and_flip(scid):
    f = bars_file(scid, [(5000, 5000), (5000, 5000), (5010, 5010), (5004, 5004)])
    r = bt.run_backtest(f, "5m", always([1, -1, 0, 0]), commission=5, slippage_ticks=1)
    assert [t["pnl"] for t in r["trades"]] == [500 - 25 - 5, 300 - 25 - 5]
    assert len(r["equity_curve"]) == 4
    assert r["equity_curve"][-1] == pytest.approx(r["total_pnl"])


def test_point_value_from_name(scid):
    prices = [(18000, 18000), (18000, 18000), (18010, 18010)]
    f = bars_file(scid, prices, name="NQU24_FUT_CME.scid")
    assert bt.run_backtest(f, "5m", always([1, 0, 0]), **FREE)["total_pnl"] == 200
    f = bars_file(scid, prices, name="other.scid")
    with pytest.raises(ValueError, match="point_value"):
        bt.run_backtest(f, "5m", always([1, 0, 0]))


def test_lookahead_is_rejected(scid):
    p = 5000 + np.cumsum(np.random.default_rng(1).choice([-0.25, 0.25], 3000))
    f = scid([(i * 60, x) for i, x in enumerate(p)])
    peek = lambda b: np.r_[np.sign(np.diff(b["close"])), 0].astype(int)
    with pytest.raises(bt.LookaheadError):
        bt.run_backtest(f, "5m", peek)
    honest = lambda b: np.r_[0, np.sign(np.diff(b["close"]))].astype(int)
    assert bt.run_backtest(f, "5m", honest)["num_trades"] > 50


def test_minimum_history_is_not_lookahead(scid):
    f = scid([(i * 300, 5000 + i % 7) for i in range(2000)])
    needs_100 = lambda b: [0] * 60 + [i // 3 % 2 for i in range(60, b["num_bars"])] if b["num_bars"] >= 100 else [0] * b["num_bars"]
    assert bt.run_backtest(f, "5m", needs_100)["num_trades"] > 0


def test_invalid_signal(scid):
    with pytest.raises(ValueError):
        bt.run_backtest(bars_file(scid, [(5000, 5000)] * 3), "5m", always([2, 0, 0]))


def test_trades_only_in_active_window(scid):
    june = dt.datetime(2024, 6, 3, 14, tzinfo=dt.timezone.utc).timestamp()
    f = bars_file(scid, [(5000 + i, 5000 + i) for i in range(6)], t0=june)
    assert bt.run_backtest(f, "5m", always([1] * 6))["num_trades"] == 0
    assert bt.run_backtest(f, "5m", always([1] * 6), trade_window=None)["num_trades"] == 1


def test_active_dates():
    c = bt.parse_contract("/x/ESU24_FUT_CME.scid")
    assert c.active_dates() == (dt.date(2024, 6, 17), dt.date(2024, 9, 13))


def test_drawdown_sees_inside_bars(scid):
    f = scid([(0, 5000), (300, 5000), (400, 4960), (599, 5002), (600, 5002)])
    r = bt.run_backtest(f, "5m", always([1, 0, 0]), **FREE)
    assert r["total_pnl"] == 100
    assert r["max_drawdown"] == 2000
    assert r["max_drawdown_pct"] == pytest.approx(2.0)


def test_sharpe_uses_time(scid):
    rng = np.random.default_rng(3)
    price = 5000 + np.cumsum(np.round(rng.normal(0.4, 4, 1000) * 4) / 4)
    flip = lambda b: [1 - i % 2 for i in range(int(b["num_bars"]))]
    run = lambda gap: bt.run_backtest(scid([(i * gap, p) for i, p in enumerate(price)]), "5m", flip,
                                      trade_window=None, **FREE)
    fast, slow = run(300), run(86400)
    assert fast["total_pnl"] == slow["total_pnl"]
    assert fast["sharpe_ratio"] > 3 * slow["sharpe_ratio"] > 0


def test_tick_mode_pays_spread_and_ignores_zero_price(scid):
    q = (5000, 4999.75, 5000)
    f = scid([(0, *q), (1, *q), (2, *q), (3, *q), (4, 0, 0, 0)])
    assert bt.run_tick_backtest(f, always([1, 0, 0, 0]), commission=0)["total_pnl"] == -12.5
    r = bt.run_tick_backtest(f, always([1, 1, 1, 1]), commission=0)
    assert r["total_pnl"] == -12.5


def test_tick_batch_size_does_not_matter(scid):
    p = 5000 + np.cumsum(np.random.default_rng(2).choice([-0.25, 0.25], 1000))
    f = scid([(i, x) for i, x in enumerate(p)])
    pick = lambda b: (np.round(b["price"] * 4).astype(int) % 3) - 1
    pnl = {n: bt.run_tick_backtest(f, pick, batch_size=n)["total_pnl"] for n in (1, 7, 1000)}
    assert len(set(pnl.values())) == 1


def test_price_bar_records_keep_their_range(tmp_path):
    a = np.array([(int(T0 * 1e6) + EPOCH_US, 500000, 501000, 499000, 500500, 10, 10, 5, 5)], REC)
    f = tmp_path / "ESU24.scid"
    f.write_bytes(HEADER + a.tobytes())
    b = bt.load_bars(str(f), "1m")
    assert [b[k][0] for k in ("open", "high", "low", "close")] == [5000, 5010, 4990, 5005]
    with pytest.raises(ValueError, match="price bars"):
        bt.run_tick_backtest(str(f), always([0]))


def test_partial_last_record_is_ignored(scid):
    assert bt.load_bars(scid([(0, 5000)], tail=b"\0" * 10), "1m")["num_bars"] == 1


def test_late_record_does_not_split_bar(scid):
    b = bt.load_bars(scid([(0, 5000), (60, 5001), (59, 4990), (61, 5002)]), "1m")
    assert list(b["low"]) == [5000, 4990]


@pytest.mark.parametrize("month,utc_hour", [(1, 23), (7, 22)])
def test_daily_bars_start_at_1800_eastern(scid, month, utc_hour):
    t = dt.datetime(2024, month, 9, utc_hour, tzinfo=dt.timezone.utc).timestamp()
    f = scid([(-60, 5000), (0, 5001), (7200, 5002), (20 * 3600, 5003)], t0=t)
    b = bt.load_bars(f, "1d")
    assert list(b["close"]) == [5000, 5003]
    assert b["timestamp"][1] == t


def test_load_bars_time_limits(scid):
    f = scid([(i * 60, 5000 + i) for i in range(5)])
    assert list(bt.load_bars(f, "1m", start=T0 + 60, end=T0 + 180)["close"]) == [5001, 5002]


# --- simulate_orders ---------------------------------------------------------------

MIN = 60_000_000
NAN = float("nan")


def sim(bars, orders, exits=(), slip=0.0, fee=0.0, per_day=9):
    """bars: (open, high, low, close) per minute, or None for a missing minute."""
    keep = [(i * MIN, *b) for i, b in enumerate(bars) if b]
    ts = np.array([k[0] for k in keep], np.int64)
    o, h, l, c = (np.array([k[j] for k in keep], float) for j in range(1, 5))
    r = bt.simulate_orders(ts, o, h, l, c, list(orders), list(exits), 0.25, slip, fee, 50.0, per_day)
    return [(int(a), int(b), x, y, w) for a, b, x, y, w in zip(
        r["entry_us"] // MIN, r["exit_us"] // MIN, r["entry_price"], r["exit_price"], r["reason"])], r


def order(ready=0, side=1, stop=NAN, target=NAN, limit=NAN, last=100, flat=100):
    return (ready * MIN, last * MIN, flat * MIN, side, limit, stop, target)


F = (100, 100, 100, 100)


def test_stop_and_target_in_one_bar_is_a_stop():
    assert sim([F, (100, 110, 90, 105)], [order(stop=95, target=105)])[0] == [(0, 1, 100, 95, "stop")]
    assert sim([F, (100, 110, 90, 95)], [order(side=-1, stop=105, target=95)])[0] == [(0, 1, 100, 105, "stop")]


def test_gap_through_stop_fills_at_open():
    assert sim([F, (90, 91, 89, 90)], [order(stop=95)])[0] == [(0, 1, 100, 90, "stop")]


def test_target_needs_a_tick_through():
    bars = [F, (100, 105, 100, 100), (100, 105.25, 100, 100)]
    assert sim(bars, [order(target=105)])[0] == [(0, 2, 100, 105, "target")]


def test_limit_needs_a_tick_through_and_worst_case_on_fill_bar():
    bars = [F, (100, 100, 95, 100), (100, 120, 94.75, 100), (100, 120, 100, 100)]
    assert sim(bars, [order(limit=95, target=110)])[0] == [(2, 3, 95, 110, "target")]
    assert sim(bars, [order(limit=95, target=110, stop=94.75)])[0] == [(2, 2, 95, 94.75, "stop")]


def test_time_exit_and_missing_minutes():
    assert sim([F, F, (103, 104, 102, 103)], [order(flat=2)])[0] == [(0, 2, 100, 103, "time")]
    gap = [F, (101, 101, 101, 101)] + [None] * 20 + [(500, 500, 500, 500)]
    assert sim(gap, [order(flat=2)])[0] == [(0, 1, 100, 101, "time")]


def test_last_entry_is_inclusive():
    assert len(sim([None, F, F], [order(last=1)])[0]) == 1
    assert len(sim([None, None, F], [order(last=1)])[0]) == 0


def test_one_position_and_daily_limit():
    assert len(sim([F] * 6, [order(0), order(2)])[0]) == 1
    quick = [order(i, flat=50, stop=100) for i in range(4)]
    assert len(sim([F] * 6, quick, per_day=2)[0]) == 2


def test_signal_exit_allows_reversal_on_the_same_bar():
    got = sim([F] * 4, [order(0), order(2, side=-1)], exits=[(0, 1), (2 * MIN, 1)])[0]
    assert [(g[0], g[1], g[4]) for g in got] == [(0, 2, "signal"), (2, 3, "data_end")]


def test_costs_and_excursion():
    _, r = sim([F, (100, 104, 97, 100), (100, 110, 100, 110)], [order(target=108)], slip=1, fee=5)
    assert r["pnl"][0] == (108 - 100.25) * 50 - 5
    assert r["mae"][0] == (97 - 100.25) * 50


def reference(b, orders, slip):
    """Plain-Python version of the market-order rules, for comparison."""
    out, free = [], -1
    for ready, last, flat, s, _, stop, target in orders:
        ready //= MIN
        if ready < free or ready >= len(b):
            continue
        entry = b[ready][0] + s * slip
        for j in range(ready, len(b)):
            o, h, l, c = b[j]
            lo, hi = (l, h) if s > 0 else (-h, -l)
            if s * o <= s * stop: px, why = o - s * slip, "stop"
            elif s * o >= s * target: px, why = o - s * slip, "target"
            elif lo <= s * stop: px, why = stop - s * slip, "stop"
            elif hi >= s * target + 0.25: px, why = target, "target"
            elif j == len(b) - 1: px, why = c - s * slip, "data_end"
            else: continue
            out.append((ready, j, entry, px, why))
            free = j + 1
            break
    return out


def test_matches_reference_on_random_data():
    rng = np.random.default_rng(0)
    for _ in range(300):
        path = 5000 + np.cumsum(rng.integers(-6, 7, (200, 4)) * 0.25, axis=None).reshape(200, 4)
        b = [(float(p[0]), float(p.max()), float(p.min()), float(p[3])) for p in path]
        orders = []
        for i in sorted(rng.choice(200, 25, replace=False)):
            s, d = int(rng.choice([-1, 1])), rng.integers(2, 60, 2) * 0.25
            orders.append(order(int(i), s, b[i][0] - s * d[0], b[i][0] + s * d[1], last=999, flat=999))
        assert sim(b, orders, slip=1, per_day=999)[0] == reference(b, orders, 0.25)
