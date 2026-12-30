use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::bar::{aggregate_bars, BarInterval};
use crate::metrics::{compute_metrics, BacktestMetrics, Equity};
use crate::position::{PositionTracker, Side};
use crate::scid::ScidFile;

pub struct Settings {
    pub commission: f64,
    pub point_value: f64,
    /// Added to buys and taken from sells, in price points (bar mode only)
    pub slippage: f64,
    pub initial_capital: f64,
    /// Positions are only held for signals known in this window (Unix microseconds)
    pub trade_start_us: i64,
    pub trade_end_us: i64,
}

fn parse_signals(raw: &[i32]) -> PyResult<Vec<Side>> {
    raw.iter()
        .map(|&s| Side::from_signal(s).map_err(pyo3::exceptions::PyValueError::new_err))
        .collect()
}

/// Run a bar-based backtest. The Python callback receives every bar at once and returns
/// one signal per bar (1=long, -1=short, 0=flat). A signal is acted on at the open of the
/// next bar, because it is only known once its own bar has closed.
pub fn run_bar_backtest(
    py: Python<'_>,
    path: &str,
    interval: &str,
    callback: &Bound<'_, PyAny>,
    cfg: &Settings,
) -> PyResult<BacktestResults> {
    let scid = ScidFile::open(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
    let bar_interval =
        BarInterval::from_str(interval).map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

    let bars = aggregate_bars(&scid, bar_interval, i64::MIN, i64::MAX);
    if bars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err("No bars generated"));
    }

    // Pre-allocate arrays
    let n = bars.len();
    let mut timestamps = Vec::with_capacity(n);
    let mut opens = Vec::with_capacity(n);
    let mut highs = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    let mut closes = Vec::with_capacity(n);
    let mut volumes = Vec::with_capacity(n);
    let mut bid_vols = Vec::with_capacity(n);
    let mut ask_vols = Vec::with_capacity(n);

    for bar in &bars {
        timestamps.push(bar.timestamp_us as f64 / 1_000_000.0); // Unix seconds
        opens.push(bar.open);
        highs.push(bar.high);
        lows.push(bar.low);
        closes.push(bar.close);
        volumes.push(bar.volume as f64);
        bid_vols.push(bar.bid_volume as f64);
        ask_vols.push(bar.ask_volume as f64);
    }

    // Convert to numpy arrays
    let ts_arr = PyArray1::from_vec(py, timestamps);
    let open_arr = PyArray1::from_vec(py, opens);
    let high_arr = PyArray1::from_vec(py, highs);
    let low_arr = PyArray1::from_vec(py, lows);
    let close_arr = PyArray1::from_vec(py, closes);
    let vol_arr = PyArray1::from_vec(py, volumes);
    let bid_arr = PyArray1::from_vec(py, bid_vols);
    let ask_arr = PyArray1::from_vec(py, ask_vols);

    // Build a dict of arrays
    let bar_data = PyDict::new(py);
    bar_data.set_item("timestamp", ts_arr)?;
    bar_data.set_item("open", open_arr)?;
    bar_data.set_item("high", high_arr)?;
    bar_data.set_item("low", low_arr)?;
    bar_data.set_item("close", close_arr)?;
    bar_data.set_item("volume", vol_arr)?;
    bar_data.set_item("bid_volume", bid_arr)?;
    bar_data.set_item("ask_volume", ask_arr)?;
    bar_data.set_item("num_bars", n)?;

    // Call the strategy once with all bars — strategy returns signal array
    let result = callback.call1((bar_data,))?;
    let signals: Vec<i32> = result.extract()?;

    if signals.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Signal array length {} != bar count {}",
            signals.len(),
            n
        )));
    }

    let signals = parse_signals(&signals)?;
    let mut tracker = PositionTracker::new(cfg.commission, cfg.point_value);
    let mut equity = Equity::default();
    for (i, bar) in bars.iter().enumerate() {
        let in_window = bar.timestamp_us >= cfg.trade_start_us && bar.timestamp_us < cfg.trade_end_us;
        let desired = if i > 0 && in_window { signals[i - 1] } else { Side::Flat };
        tracker.move_to(desired, bar.open + cfg.slippage, bar.open - cfg.slippage, bar.timestamp_us);
        let worst = tracker.worst_equity(bar.high, bar.low);
        if i + 1 == n {
            let end = bar.timestamp_us + bar_interval.0 as i64 * 1_000_000;
            tracker.move_to(Side::Flat, bar.close + cfg.slippage, bar.close - cfg.slippage, end);
        }
        if in_window {
            equity.push(bar.timestamp_us, tracker.equity(bar.close), worst);
        } else if let Some(last) = equity.close.last_mut() {
            *last = tracker.running_pnl;
        }
    }

    let metrics = compute_metrics(&tracker.trades, &equity, cfg.initial_capital);
    Ok(BacktestResults { metrics, trades: tracker.trades, equity_curve: equity.close })
}

/// Run a tick-based backtest. Sends batches of ticks to the callback. A signal is acted
/// on at the next tick: buys pay the ask and sells receive the bid.
pub fn run_tick_backtest(
    py: Python<'_>,
    path: &str,
    batch_size: usize,
    callback: &Bound<'_, PyAny>,
    cfg: &Settings,
) -> PyResult<BacktestResults> {
    let scid = ScidFile::open(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

    if batch_size == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("batch_size must be at least 1"));
    }
    if scid.num_records > 0 && scid.is_bar_record(0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "This file holds price bars, not ticks. Use run_backtest instead",
        ));
    }

    let mut tracker = PositionTracker::new(cfg.commission, cfg.point_value);
    let mut equity = Equity::default();
    let mut pending = Side::Flat;
    let mut last: Option<Quote> = None;
    let total = scid.num_records;
    let mut offset = 0usize;

    while offset < total {
        let end = (offset + batch_size).min(total);
        let batch_len = end - offset;

        let mut timestamps = Vec::with_capacity(batch_len);
        let mut prices = Vec::with_capacity(batch_len);
        let mut bids = Vec::with_capacity(batch_len);
        let mut asks = Vec::with_capacity(batch_len);
        let mut volumes = Vec::with_capacity(batch_len);
        let mut bid_vols = Vec::with_capacity(batch_len);
        let mut ask_vols = Vec::with_capacity(batch_len);

        for i in offset..end {
            let tick = scid.tick(i);
            if tick.price <= 0.0 {
                continue;
            }
            timestamps.push(tick.timestamp_us as f64 / 1_000_000.0);
            prices.push(tick.price);
            bids.push(tick.bid);
            asks.push(tick.ask);
            volumes.push(tick.volume as f64);
            bid_vols.push(tick.bid_volume as f64);
            ask_vols.push(tick.ask_volume as f64);
        }

        let actual_len = timestamps.len();
        if actual_len == 0 {
            offset = end;
            continue;
        }

        let tick_data = PyDict::new(py);
        tick_data.set_item("timestamp", PyArray1::from_vec(py, timestamps))?;
        tick_data.set_item("price", PyArray1::from_vec(py, prices))?;
        tick_data.set_item("bid", PyArray1::from_vec(py, bids))?;
        tick_data.set_item("ask", PyArray1::from_vec(py, asks))?;
        tick_data.set_item("volume", PyArray1::from_vec(py, volumes))?;
        tick_data.set_item("bid_volume", PyArray1::from_vec(py, bid_vols))?;
        tick_data.set_item("ask_volume", PyArray1::from_vec(py, ask_vols))?;
        tick_data.set_item("num_ticks", actual_len)?;

        let result = callback.call1((tick_data,))?;
        let signals: Vec<i32> = result.extract()?;

        if signals.len() != actual_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Signal array length {} != tick batch size {}",
                signals.len(),
                actual_len
            )));
        }

        let signals = parse_signals(&signals)?;
        let mut tick_idx = 0;
        for i in offset..end {
            let tick = scid.tick(i);
            if tick.price <= 0.0 {
                continue;
            }
            let q = Quote::new(&tick);
            let in_window = q.time_us >= cfg.trade_start_us && q.time_us < cfg.trade_end_us;
            tracker.move_to(if in_window { pending } else { Side::Flat }, q.buy, q.sell, q.time_us);
            if in_window {
                let value = tracker.equity(q.price);
                equity.push(q.time_us, value, value);
            } else if let Some(v) = equity.close.last_mut() {
                *v = tracker.running_pnl;
            }
            pending = signals[tick_idx];
            last = Some(q);
            tick_idx += 1;
        }

        offset = end;
    }

    // Close any open position at the last valid tick
    if let Some(q) = last {
        tracker.move_to(Side::Flat, q.buy, q.sell, q.time_us);
        if let Some(v) = equity.close.last_mut() {
            *v = tracker.running_pnl;
        }
    }

    let metrics = compute_metrics(&tracker.trades, &equity, cfg.initial_capital);
    Ok(BacktestResults { metrics, trades: tracker.trades, equity_curve: equity.close })
}

struct Quote {
    time_us: i64,
    price: f64,
    buy: f64,
    sell: f64,
}

impl Quote {
    /// Uses the trade price when the recorded bid or ask is missing.
    fn new(t: &crate::scid::Tick) -> Self {
        Quote {
            time_us: t.timestamp_us,
            price: t.price,
            buy: if t.ask > 0.0 { t.ask.max(t.price) } else { t.price },
            sell: if t.bid > 0.0 { t.bid.min(t.price) } else { t.price },
        }
    }
}

pub struct BacktestResults {
    pub metrics: BacktestMetrics,
    pub trades: Vec<crate::position::Trade>,
    pub equity_curve: Vec<f64>,
}
