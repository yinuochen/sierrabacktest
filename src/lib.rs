mod bar;
mod calendar;
mod engine;
mod metrics;
mod position;
mod scid;
mod simulate;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use bar::{aggregate_bars, BarInterval};
use scid::ScidFile;

/// Load raw ticks from an SCID file. Returns a dict of numpy arrays.
#[pyfunction]
fn load_scid(py: Python<'_>, path: &str) -> PyResult<Py<PyDict>> {
    let scid = ScidFile::open(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
    let n = scid.num_records;

    let mut timestamps = Vec::with_capacity(n);
    let mut prices = Vec::with_capacity(n);
    let mut bids = Vec::with_capacity(n);
    let mut asks = Vec::with_capacity(n);
    let mut volumes = Vec::with_capacity(n);
    let mut bid_vols = Vec::with_capacity(n);
    let mut ask_vols = Vec::with_capacity(n);
    let mut num_trades = Vec::with_capacity(n);

    for i in 0..n {
        let tick = scid.tick(i);
        timestamps.push(tick.timestamp_us as f64 / 1_000_000.0);
        prices.push(tick.price);
        bids.push(tick.bid);
        asks.push(tick.ask);
        volumes.push(tick.volume as f64);
        bid_vols.push(tick.bid_volume as f64);
        ask_vols.push(tick.ask_volume as f64);
        num_trades.push(tick.num_trades as f64);
    }

    let d = PyDict::new(py);
    d.set_item("timestamp", PyArray1::from_vec(py, timestamps))?;
    d.set_item("price", PyArray1::from_vec(py, prices))?;
    d.set_item("bid", PyArray1::from_vec(py, bids))?;
    d.set_item("ask", PyArray1::from_vec(py, asks))?;
    d.set_item("volume", PyArray1::from_vec(py, volumes))?;
    d.set_item("bid_volume", PyArray1::from_vec(py, bid_vols))?;
    d.set_item("ask_volume", PyArray1::from_vec(py, ask_vols))?;
    d.set_item("num_trades", PyArray1::from_vec(py, num_trades))?;
    d.set_item("num_records", n)?;

    Ok(d.into())
}

fn to_us(secs: Option<f64>, default: i64) -> i64 {
    secs.map_or(default, |s| (s * 1_000_000.0).round() as i64)
}

/// Load SCID data aggregated into bars. Returns dict of numpy arrays.
/// Only records with start <= time < end (Unix seconds) are read into bars.
#[pyfunction]
#[pyo3(signature = (path, interval, start=None, end=None))]
fn load_bars(
    py: Python<'_>,
    path: &str,
    interval: &str,
    start: Option<f64>,
    end: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let scid = ScidFile::open(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
    let bar_interval =
        BarInterval::from_str(interval).map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
    let bars = aggregate_bars(&scid, bar_interval, to_us(start, i64::MIN), to_us(end, i64::MAX));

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
        timestamps.push(bar.timestamp_us as f64 / 1_000_000.0);
        opens.push(bar.open);
        highs.push(bar.high);
        lows.push(bar.low);
        closes.push(bar.close);
        volumes.push(bar.volume as f64);
        bid_vols.push(bar.bid_volume as f64);
        ask_vols.push(bar.ask_volume as f64);
    }

    let d = PyDict::new(py);
    d.set_item("timestamp", PyArray1::from_vec(py, timestamps))?;
    d.set_item("open", PyArray1::from_vec(py, opens))?;
    d.set_item("high", PyArray1::from_vec(py, highs))?;
    d.set_item("low", PyArray1::from_vec(py, lows))?;
    d.set_item("close", PyArray1::from_vec(py, closes))?;
    d.set_item("volume", PyArray1::from_vec(py, volumes))?;
    d.set_item("bid_volume", PyArray1::from_vec(py, bid_vols))?;
    d.set_item("ask_volume", PyArray1::from_vec(py, ask_vols))?;
    d.set_item("num_bars", n)?;

    Ok(d.into())
}

/// Bar-based backtest. Called through backtest.run_backtest, which fills in the defaults.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_bars(
    py: Python<'_>,
    path: &str,
    interval: &str,
    callback: &Bound<'_, PyAny>,
    commission: f64,
    point_value: f64,
    slippage: f64,
    initial_capital: f64,
    trade_start: Option<f64>,
    trade_end: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let cfg = engine::Settings {
        commission,
        point_value,
        slippage,
        initial_capital,
        trade_start_us: to_us(trade_start, i64::MIN),
        trade_end_us: to_us(trade_end, i64::MAX),
    };
    results_to_dict(py, engine::run_bar_backtest(py, path, interval, callback, &cfg)?)
}

/// Tick-based backtest. Called through backtest.run_tick_backtest.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_ticks(
    py: Python<'_>,
    path: &str,
    callback: &Bound<'_, PyAny>,
    batch_size: usize,
    commission: f64,
    point_value: f64,
    initial_capital: f64,
    trade_start: Option<f64>,
    trade_end: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let cfg = engine::Settings {
        commission,
        point_value,
        slippage: 0.0,
        initial_capital,
        trade_start_us: to_us(trade_start, i64::MIN),
        trade_end_us: to_us(trade_end, i64::MAX),
    };
    results_to_dict(py, engine::run_tick_backtest(py, path, batch_size, callback, &cfg)?)
}

/// Simulate entry orders with stops, targets and session exits on 1-minute bars.
/// `ticks` optionally names the .scid file the bars came from. Minutes in which an order, stop,
/// target or cancel level is reached are then replayed tick by tick, and `on_ticks` says which
/// trades were decided by ticks alone.
/// All times are Unix microseconds. Returns a dict of arrays, one row per trade.
///
/// `conditions` optionally gives (trigger, cancel_low, cancel_high, after_stop) for each order,
/// NaN for no price.
/// A triggered order enters once price trades at `trigger`, or starts waiting at its limit then.
/// An unfilled order is cancelled once price trades at or beyond a cancel level.
/// An `after_stop` order only starts waiting once a trade that day has been stopped out.
#[pyfunction]
#[pyo3(signature = (ts, open, high, low, close, orders, exits, tick, slippage_ticks, commission,
                    point_value, max_per_day, conditions=None, ticks=None))]
#[allow(clippy::too_many_arguments)]
fn simulate_orders<'py>(
    py: Python<'py>,
    ts: PyReadonlyArray1<'py, i64>,
    open: PyReadonlyArray1<'py, f64>,
    high: PyReadonlyArray1<'py, f64>,
    low: PyReadonlyArray1<'py, f64>,
    close: PyReadonlyArray1<'py, f64>,
    orders: Vec<(i64, i64, i64, i32, f64, f64, f64)>,
    exits: Vec<(i64, i32)>,
    tick: f64,
    slippage_ticks: f64,
    commission: f64,
    point_value: f64,
    max_per_day: usize,
    conditions: Option<Vec<(f64, f64, f64, bool)>>,
    ticks: Option<&str>,
) -> PyResult<Py<PyDict>> {
    let err = |m: &str| pyo3::exceptions::PyValueError::new_err(m.to_string());
    let file = ticks.map(ScidFile::open).transpose().map_err(pyo3::exceptions::PyIOError::new_err)?;
    let bars = simulate::Minutes {
        ticks: file.as_ref(),
        ts: ts.as_slice()?,
        open: open.as_slice()?,
        high: high.as_slice()?,
        low: low.as_slice()?,
        close: close.as_slice()?,
    };
    let n = bars.ts.len();
    if [bars.open.len(), bars.high.len(), bars.low.len(), bars.close.len()].iter().any(|&l| l != n) {
        return Err(err("Bar arrays have different lengths"));
    }
    if bars.ts.windows(2).any(|w| w[0] >= w[1]) {
        return Err(err("Bar times must be strictly increasing"));
    }
    let conditions = conditions.unwrap_or_else(|| vec![(f64::NAN, f64::NAN, f64::NAN, false); orders.len()]);
    if conditions.len() != orders.len() {
        return Err(err("conditions needs one row per order"));
    }
    let orders: Vec<simulate::Order> = orders
        .into_iter()
        .zip(conditions)
        .map(|((ready_us, last_entry_us, flat_us, side, limit, stop, target), (trigger, cancel_low, cancel_high, after_stop))| simulate::Order {
            ready_us,
            last_entry_us,
            flat_us,
            side,
            trigger,
            limit,
            stop,
            target,
            cancel_low,
            cancel_high,
            after_stop,
        })
        .collect();
    if orders.iter().any(|o| o.side.abs() != 1) {
        return Err(err("Order side must be 1 or -1"));
    }
    if orders.windows(2).any(|w| w[0].ready_us > w[1].ready_us) {
        return Err(err("Orders must be sorted by time"));
    }
    let exits: Vec<simulate::Exit> =
        exits.into_iter().map(|(ready_us, side)| simulate::Exit { ready_us, side }).collect();
    if exits.windows(2).any(|w| w[0].ready_us > w[1].ready_us) {
        return Err(err("Exits must be sorted by time"));
    }
    let costs = simulate::Costs { tick, slippage_ticks, commission, point_value };
    let fills = simulate::simulate(&bars, &orders, &exits, &costs, max_per_day).map_err(|e| err(&e))?;

    let d = PyDict::new(py);
    let col = |f: fn(&simulate::Fill) -> f64| PyArray1::from_vec(py, fills.iter().map(f).collect());
    d.set_item("order", PyArray1::from_vec(py, fills.iter().map(|f| f.order as i64).collect()))?;
    d.set_item("entry_us", PyArray1::from_vec(py, fills.iter().map(|f| f.entry_us).collect()))?;
    d.set_item("exit_us", PyArray1::from_vec(py, fills.iter().map(|f| f.exit_us).collect()))?;
    d.set_item("entry_price", col(|f| f.entry_price))?;
    d.set_item("exit_price", col(|f| f.exit_price))?;
    d.set_item("pnl", col(|f| f.pnl))?;
    d.set_item("mae", col(|f| f.mae))?;
    d.set_item("mfe", col(|f| f.mfe))?;
    d.set_item("on_ticks", PyArray1::from_vec(py, fills.iter().map(|f| f.on_ticks).collect()))?;
    d.set_item("reason", fills.iter().map(|f| f.reason).collect::<Vec<_>>())?;
    Ok(d.into())
}

fn results_to_dict(py: Python<'_>, results: engine::BacktestResults) -> PyResult<Py<PyDict>> {
    let m = &results.metrics;
    let d = PyDict::new(py);
    d.set_item("total_pnl", m.total_pnl)?;
    d.set_item("num_trades", m.num_trades)?;
    d.set_item("num_wins", m.num_wins)?;
    d.set_item("num_losses", m.num_losses)?;
    d.set_item("win_rate", m.win_rate)?;
    d.set_item("profit_factor", m.profit_factor)?;
    d.set_item("avg_win", m.avg_win)?;
    d.set_item("avg_loss", m.avg_loss)?;
    d.set_item("largest_win", m.largest_win)?;
    d.set_item("largest_loss", m.largest_loss)?;
    d.set_item("max_drawdown", m.max_drawdown)?;
    d.set_item("max_drawdown_pct", m.max_drawdown_pct)?;
    d.set_item("sharpe_ratio", m.sharpe_ratio)?;
    d.set_item("avg_holding_time_secs", m.avg_holding_time_secs)?;
    d.set_item("num_long", m.num_long)?;
    d.set_item("num_short", m.num_short)?;
    d.set_item(
        "equity_curve",
        PyArray1::from_vec(py, results.equity_curve),
    )?;

    // Trade list
    let trades: Vec<Py<PyDict>> = results
        .trades
        .iter()
        .map(|t| {
            let td = PyDict::new(py);
            td.set_item("entry_time", t.entry_time_us as f64 / 1_000_000.0)
                .unwrap();
            td.set_item("exit_time", t.exit_time_us as f64 / 1_000_000.0)
                .unwrap();
            td.set_item(
                "side",
                match t.side {
                    position::Side::Long => "long",
                    position::Side::Short => "short",
                    position::Side::Flat => "flat",
                },
            )
            .unwrap();
            td.set_item("entry_price", t.entry_price).unwrap();
            td.set_item("exit_price", t.exit_price).unwrap();
            td.set_item("pnl", t.pnl).unwrap();
            td.into()
        })
        .collect();
    d.set_item("trades", trades)?;

    Ok(d.into())
}

/// PyO3 module
#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_scid, m)?)?;
    m.add_function(wrap_pyfunction!(load_bars, m)?)?;
    m.add_function(wrap_pyfunction!(run_bars, m)?)?;
    m.add_function(wrap_pyfunction!(run_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_orders, m)?)?;
    Ok(())
}
