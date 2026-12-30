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


def sim(bars, orders, exits=(), slip=0.0, fee=0.0, per_day=9, cond=None):
    """bars: (open, high, low, close) per minute, or None for a missing minute."""
    keep = [(i * MIN, *b) for i, b in enumerate(bars) if b]
    ts = np.array([k[0] for k in keep], np.int64)
    o, h, l, c = (np.array([k[j] for k in keep], float) for j in range(1, 5))
    cond = cond and [(*x, False)[:4] for x in cond]
    r = bt.simulate_orders(ts, o, h, l, c, list(orders), list(exits), 0.25, slip, fee, 50.0, per_day, cond)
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


# --- triggers, cancel levels and several waiting orders ----------------------------

def test_trigger_fills_at_the_level_or_at_a_worse_open():
    up = [(101, NAN, NAN)]
    assert sim([F, (100, 102, 100, 102)], [order()], cond=up, slip=1)[0][0][:3] == (1, 1, 101.25)
    assert sim([F, (103, 104, 103, 104)], [order()], cond=up, slip=1)[0][0][:3] == (1, 1, 103.25)
    down = [(99, NAN, NAN)]
    assert sim([F, (100, 100, 98, 98)], [order(side=-1)], cond=down, slip=1)[0][0][:3] == (1, 1, 98.75)
    assert sim([F, (100, 100.75, 100, 100)], [order()], cond=up)[0] == []


def test_stop_on_the_trigger_bar_assumes_the_worse_order_of_events():
    bars = [F, (100, 110, 95, 110)]
    assert sim(bars, [order(stop=96, target=105)], cond=[(101, NAN, NAN)])[0] == [(1, 1, 101, 96, "stop")]


def test_pullback_waits_for_trigger_then_the_next_bar():
    pull = [(105, NAN, NAN)]
    dip_first = [(100, 101, 98, 100), (100, 106, 98, 104), (104, 104, 102.25, 103), (103, 103, 101.75, 103)]
    assert sim(dip_first, [order(limit=102)], cond=pull)[0][0][:3] == (3, 3, 102)
    assert sim(dip_first[:1] * 4, [order(limit=102)], cond=pull)[0] == []


def test_cancel_levels():
    bars = [F, (104, 106, 104, 104), (104, 110, 104, 104), (104, 104, 101, 103)]
    o = [order(1, limit=102)]
    assert len(sim(bars, o, cond=[(105, NAN, NAN)])[0]) == 1
    assert sim(bars, o, cond=[(105, NAN, 110)])[0] == []
    # Price passes the limit on its way down to the cancel level, so the order fills first.
    assert len(sim(bars, o, cond=[(105, 101, NAN)])[0]) == 1


def test_first_of_two_waiting_orders_wins():
    both = [order(stop=96), order(side=-1, stop=104)]
    levels = [(101, NAN, NAN), (99, NAN, NAN)]
    _, r = sim([F, (100, 100, 98, 98), (98, 105, 98, 105)], both, cond=levels, per_day=1)
    assert list(r["order"]) == [1]
    # Both inside one bar: the worse result is kept.
    _, r = sim([F, (100, 102, 98, 102), (102, 110, 102, 110)], both, cond=levels, per_day=1)
    assert list(r["order"]) == [1] and r["pnl"][0] < 0
    # Both at one bar's open: the same rule, whichever is listed first.
    limits = [order(1, limit=102, stop=90), order(1, side=-1, limit=98, stop=110)]
    for orders in (limits, limits[::-1]):
        _, r = sim([F, F, (100, 112, 100, 112)], orders, per_day=1)
        assert orders[r["order"][0]][3] == -1 and len(r["order"]) == 1
    # An order that waits must not block one that fills sooner.
    _, r = sim([F, F, F, (100, 100, 94, 94)], [order(limit=95), order(1)], per_day=1)
    assert list(r["order"]) == [1]


def reference_entry(b, o, cond):
    """Plain-Python version of the entry rules, using buy-side prices."""
    ready, last, _, s, limit, _, _ = o
    trigger, low, high = cond
    armed = trigger != trigger
    for i in range(ready // MIN, min(len(b), last // MIN + 1)):
        op, hi, lo, _ = b[i]
        up, down = (hi, lo) if s > 0 else (-lo, -hi)
        live = armed or s * op >= s * trigger
        armed = live
        if live and limit != limit: return i, op, False
        if live and s * op <= s * limit - 0.25: return i, op, False
        if op <= low or op >= high: return None
        if live and down <= s * limit - 0.25: return i, limit, True
        if not live and up >= s * trigger:
            if limit != limit: return i, trigger, True
            armed = True
        if lo <= low or hi >= high: return None
    return None


def test_entries_match_reference_on_random_data():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(2000):
        path = 5000 + np.cumsum(rng.integers(-6, 7, (60, 4)) * 0.25, axis=None).reshape(60, 4)
        b = [(float(p[0]), float(p.max()), float(p.min()), float(p[3])) for p in path]
        s, start = int(rng.choice([-1, 1])), b[5][0]
        maybe = lambda v: float(v) if rng.random() < 0.6 else NAN
        trigger = maybe(start + s * rng.integers(0, 20) * 0.25)
        limit = maybe((start if trigger != trigger else trigger) - s * rng.integers(0, 20) * 0.25)
        cond = (trigger, maybe(start - rng.integers(4, 40) * 0.25), maybe(start + rng.integers(4, 40) * 0.25))
        o = order(5, side=s, limit=limit, last=50, flat=59)
        want = reference_entry(b, o, cond)
        got, _ = sim(b, [o], cond=[cond])
        assert [(g[0], g[2]) for g in got] == ([want[:2]] if want else [])
        seen.add((trigger == trigger, limit == limit, want is None, bool(want and want[2])))
    assert len(seen) >= 9


def test_second_trade_only_after_a_stop():
    """A buy at 101 with its stop at 96, then a sell at 98 once price has traded at 97."""
    first, second = order(stop=96, target=106), order(side=-1, limit=98, stop=103)
    cond = [(101, NAN, NAN), (97, NAN, NAN, True)]
    up, bounce = (100, 101, 100, 101), (95, 98.25, 95, 98)
    stopped = [F, up, (101, 101, 95, 95), bounce, F]
    assert [g[:4] for g in sim(stopped, [first, second], cond=cond, per_day=2)[0]][:2] == [(1, 2, 101, 96), (3, 4, 98, 100)]
    assert len(sim(stopped, [first, second], cond=cond, per_day=1)[0]) == 1
    won = [F, up, (101, 107, 101, 101), (96, 96, 95, 95), bounce, F]
    assert [g[4] for g in sim(won, [first, second], cond=cond, per_day=2)[0]] == ["target"]
    # Alone it never starts, and a cancel level reached before the stop-out still counts.
    assert sim(stopped, [second], cond=cond[1:], per_day=2)[0] == []
    cancelled = [cond[0], (97, NAN, 101, True)]
    assert len(sim(stopped, [first, second], cond=cancelled, per_day=2)[0]) == 1


def test_same_side_second_trade_needs_a_new_break():
    first, second = order(stop=96, target=120), order(limit=101, stop=96)
    cond = [(101, NAN, NAN), (101, NAN, NAN, True)]
    drop = [F, (100, 101, 100, 101), (101, 101, 95, 95), (95, 97, 94, 96)]
    assert len(sim(drop, [first, second], cond=cond, per_day=2)[0]) == 1
    again = drop + [(96, 102, 96, 102), (102, 102, 100.75, 101), (101, 101, 101, 101)]
    assert sim(again, [first, second], cond=cond, per_day=2)[0][1][:3] == (5, 6, 101)


def test_second_trade_matches_reference_on_random_data():
    rng = np.random.default_rng(2)
    second_trades = 0
    for _ in range(1500):
        path = 5000 + np.cumsum(rng.integers(-6, 7, (60, 4)) * 0.25, axis=None).reshape(60, 4)
        b = [(float(p[0]), float(p.max()), float(p.min()), float(p[3])) for p in path]
        s, t, px = int(rng.choice([-1, 1])), int(rng.choice([-1, 1])), b[5][0]
        first = order(5, side=s, stop=px - s * 5, target=px + s * 5, last=50, flat=59)
        level = px + t * float(rng.integers(0, 16)) * 0.25
        limit = level - t * float(rng.integers(0, 8)) * 0.25
        low, high = px - float(rng.integers(8, 60)) * 0.25, px + float(rng.integers(8, 60)) * 0.25
        second = order(5, side=t, limit=limit, last=50, flat=59)
        one, _ = sim(b, [first], cond=[(NAN, NAN, NAN)], per_day=1)
        got, _ = sim(b, [first, second], cond=[(NAN, NAN, NAN), (level, low, high, True)], per_day=2)
        want = None
        if one and one[0][4] == "stop":
            out = one[0][1]
            if not any(x[2] <= low or x[1] >= high for x in b[5 : out + 1]):
                want = reference_entry(b, order(out + 1, side=t, limit=limit, last=50, flat=59), (level, low, high))
        assert got[:1] == one
        assert [(g[0], g[2]) for g in got[1:]] == ([want[:2]] if want else [])
        second_trades += bool(want)
    assert second_trades > 50


# --- fills on ticks ----------------------------------------------------------------

def tick_sim(scid, rows, orders, exits=(), cond=None, per_day=9, slip=0, minutes=None):
    """rows: (minute, price) ticks after T0. Order times count minutes from T0."""
    path = scid([(m * 60, p) for m, p in rows])
    b = bt.load_bars(minutes or path, "1m")
    t0 = int(T0 * 1e6)
    shift = lambda o: tuple(v + t0 for v in o[:3]) + o[3:]
    cond = cond and [(*x, False)[:4] for x in cond]
    r = bt.simulate_orders(
        (b["timestamp"] * 1e6).astype(np.int64), *(b[k] for k in ("open", "high", "low", "close")),
        [shift(o) for o in orders], [(t + t0, s) for t, s in exits], 0.25, slip, 0.0, 50.0, per_day, cond, path)
    return [(round((a - t0) / 1e6), round((z - t0) / 1e6), x, y, w) for a, z, x, y, w in zip(
        r["entry_us"], r["exit_us"], r["entry_price"], r["exit_price"], r["reason"])], r


def test_ticks_decide_whether_stop_or_target_came_first(scid):
    o = [order(stop=95, target=105)]
    up_first = [(0, 100), (1.1, 105.25), (1.2, 95), (2, 95)]
    got, r = tick_sim(scid, up_first, o, slip=1)
    assert got == [(0, 66, 100.25, 105, "target")] and list(r["on_ticks"]) == [True]
    down_first = [(0, 100), (1.1, 95), (1.2, 105.25), (2, 105)]
    assert tick_sim(scid, down_first, o)[0] == [(0, 66, 100, 95, "stop")]


def test_tick_prices(scid):
    # A jump past the stop fills at the traded price. A target fills at its own price, a tick through.
    assert tick_sim(scid, [(0, 100), (0.5, 94), (1, 94)], [order(stop=95)], slip=1)[0][0][2:] == (100.25, 93.75, "stop")
    touch = [(0, 100), (0.5, 105), (1, 105), (1.5, 107), (2, 107)]
    assert tick_sim(scid, touch, [order(target=105)])[0] == [(0, 90, 100, 105, "target")]
    # A breakout fills at the first trade at or beyond its level.
    jump = [(0, 100), (0.5, 101.5), (1, 101)]
    assert tick_sim(scid, jump, [order()], cond=[(101, NAN, NAN)], slip=1)[0][0][:3] == (30, 60, 101.75)
    # A limit order already waiting fills at its price, even at a minute's first trade.
    # One that starts there gets the better price.
    fall = [(0, 100), (1, 97), (2, 97)]
    assert tick_sim(scid, fall, [order(limit=98)])[0][0][:3] == (60, 120, 98)
    assert tick_sim(scid, fall, [order(1, limit=98)])[0][0][:3] == (60, 120, 97)


def test_pullback_timing_stays_on_whole_minutes(scid):
    pull = dict(orders=[order(1, limit=102)], cond=[(105, NAN, NAN)])
    # The level trades mid-minute: the dip in the same minute does not count.
    assert tick_sim(scid, [(0, 100), (1, 100), (1.2, 105), (1.5, 101), (2, 103), (3, 103)], **pull)[0] == []
    assert tick_sim(scid, [(0, 100), (1, 100), (1.2, 105), (2, 103), (2.5, 101), (3, 101)], **pull)[0][0][:3] == (150, 180, 102)
    # The minute opens at the level: the same minute counts.
    assert tick_sim(scid, [(0, 100), (1, 105), (1.5, 101), (2, 103)], **pull)[0][0][:3] == (90, 120, 102)


def test_minutes_that_are_not_ticks_or_do_not_match(tmp_path, scid):
    a = np.array([(int((T0 + 60 * i) * 1e6) + EPOCH_US, *(p * 100 for p in b), 9, 9, 5, 4)
                  for i, b in enumerate([F, (100, 110, 90, 105), F])], REC)
    f = tmp_path / "bars.scid"
    f.write_bytes(HEADER + a.tobytes())
    b, t0 = bt.load_bars(str(f), "1m"), int(T0 * 1e6)
    columns = [(b["timestamp"] * 1e6).astype(np.int64), *(b[k] for k in ("open", "high", "low", "close"))]
    one = [(t0, t0 + 9 * MIN, t0 + 9 * MIN, 1, NAN, 95.0, 105.0)]
    r = bt.simulate_orders(*columns, one, [], 0.25, 0.0, 0.0, 50.0, 1, None, str(f))
    assert r["reason"] == ["stop"] and list(r["on_ticks"]) == [False]
    other = scid([(0, 100), (60, 101)], name="other.scid")
    with pytest.raises(ValueError, match="does not match"):
        bt.simulate_orders(*columns, one, [], 0.25, 0.0, 0.0, 50.0, 1, None, other)


def reference_ticks(rows, orders, cond, slip):
    """Plain-Python tick simulation: one position, first fill wins, two trades a day at most."""
    minute = [int(m) for m, _ in rows]
    opens = [i == 0 or minute[i] != minute[i - 1] for i in range(len(rows))]
    price = [p for _, p in rows]

    def enter(o, c, start):
        ready, last, _, s, limit, _, _ = o
        trigger, low, high = c[:3]
        if any(p <= low or p >= high for m, p in zip(minute, price) if ready // MIN <= m < start):
            return None
        waits_from = start if trigger != trigger else None
        fresh = True
        for i, p in enumerate(price):
            if minute[i] < start: continue
            if minute[i] > last // MIN: return None
            if waits_from is None and s * p >= s * trigger:
                waits_from = minute[i] + (not opens[i] and limit == limit)
            if waits_from is not None and minute[i] >= waits_from:
                if limit != limit: return i, p + s * slip
                if s * p <= s * limit - 0.25: return i, p if fresh else limit
                fresh = False
            if p <= low or p >= high: return None
        return None

    def leave(i, o):
        _, _, flat, s, _, stop, target = o
        for j in range(i, len(price)):
            p = price[j]
            if minute[j] >= flat // MIN: return j, p - s * slip, "time"
            if s * p <= s * stop: return j, p - s * slip, "stop"
            if j == i and s * p >= s * target: return j, p - s * slip, "target"
            if s * p >= s * target + 0.25: return j, target, "target"
        return len(price) - 1, price[-1] - s * slip, "data_end"

    out, start, used = [], 0, set()
    while len(out) < 2:
        stopped = bool(out) and out[-1][4] == "stop"
        found = []
        for k, (o, c) in enumerate(zip(orders, cond)):
            if k in used or (not stopped if c[3] else o[0] // MIN < start): continue
            e = enter(o, c, max(start, o[0] // MIN))
            if e: found.append((e[0], k, e[1]))
        if not found: return out
        first = min(f[0] for f in found)
        results = []
        for i, k, px in (f for f in found if f[0] == first):
            j, exit_px, why = leave(i, orders[k])
            results.append(((exit_px - px) * orders[k][3], k, j, (i, j, px, exit_px, why)))
        _, k, j, trade = min(results, key=lambda r: r[0])
        used.add(k)
        out.append(trade)
        start = minute[j] + 1
    return out


def test_ticks_match_reference_on_random_data(scid):
    rng = np.random.default_rng(5)
    reasons, second, limits = {}, 0, 0
    for _ in range(1500):
        n = 400
        when = np.sort(rng.integers(0, 40 * 60, n)) / 60
        path = 5000 + np.cumsum(rng.integers(-3, 4, n)) * 0.25
        rows = [(float(w), float(p)) for w, p in zip(when, path)]
        px = next(p for w, p in rows if w >= 5)
        maybe = lambda v, share=0.6: float(v) if rng.random() < share else NAN
        orders, cond = [], []
        for late in (False, False, True, True):
            s = int(rng.choice([-1, 1]))
            trigger = maybe(px + s * rng.integers(0, 16) * 0.25)
            limit = maybe((px if trigger != trigger else trigger) - s * rng.integers(0, 12) * 0.25)
            base = limit if limit == limit else trigger if trigger == trigger else px
            orders.append(order(5, side=s, limit=limit, stop=maybe(base - s * rng.integers(1, 40) * 0.25, 0.8),
                                target=maybe(base + s * rng.integers(1, 60) * 0.25, 0.8), last=30, flat=35))
            cond.append((trigger, maybe(px - rng.integers(4, 60) * 0.25, 0.3), maybe(px + rng.integers(4, 60) * 0.25, 0.3), late))
        want = reference_ticks(rows, orders, cond, 0.25)
        got, r = tick_sim(scid, rows, orders, cond=cond, per_day=2, slip=1)
        assert [g[2:] for g in got] == [w[2:] for w in want]
        for g, w in zip(got, want):
            # Time exits are stamped with the minute, everything else with the tick.
            assert g[0] == round(rows[w[0]][0] * 60)
            assert g[1] == (35 * 60 if g[4] == "time" else round(rows[w[1]][0] * 60))
        assert all(r["on_ticks"])
        second += len(got) == 2
        limits += sum(orders[k][4] == orders[k][4] for k in r["order"])
        for g in got: reasons[g[4]] = reasons.get(g[4], 0) + 1
    assert second > 150 and limits > 300 and min(reasons[k] for k in ("stop", "target", "time")) > 50
