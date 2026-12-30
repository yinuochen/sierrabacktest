//! Order simulation on 1-minute bars: stops, targets, session exits and costs.
//!
//! When a bar leaves the order of events unknown, the worse outcome is assumed.

pub struct Minutes<'a> {
    pub ts: &'a [i64],
    pub open: &'a [f64],
    pub high: &'a [f64],
    pub low: &'a [f64],
    pub close: &'a [f64],
}

/// One entry order. Times are Unix microseconds. NaN means "none" for prices.
#[derive(Clone, Copy)]
pub struct Order {
    /// When the signal bar closed. The order can fill from here on.
    pub ready_us: i64,
    /// Latest allowed fill time, inclusive.
    pub last_entry_us: i64,
    /// The position is closed at the first bar at or after this time.
    pub flat_us: i64,
    pub side: i32,
    pub limit: f64,
    pub stop: f64,
    pub target: f64,
}

/// A request to leave an open position, known at `ready_us`. Side 1 closes longs,
/// -1 closes shorts, 0 closes either.
#[derive(Clone, Copy)]
pub struct Exit {
    pub ready_us: i64,
    pub side: i32,
}

pub struct Costs {
    pub tick: f64,
    pub slippage_ticks: f64,
    pub commission: f64,
    pub point_value: f64,
}

pub struct Fill {
    pub order: usize,
    pub entry_us: i64,
    pub exit_us: i64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub reason: &'static str,
    pub pnl: f64,
    /// Worst open loss and best open profit, before commission
    pub mae: f64,
    pub mfe: f64,
}

const EPS: f64 = 1e-9;

/// Runs orders in time order with at most one open position and `max_per_day` entries
/// per `flat_us` value. Orders that arrive while a position is open are dropped.
pub fn simulate(m: &Minutes, orders: &[Order], exits: &[Exit], c: &Costs, max_per_day: usize) -> Vec<Fill> {
    let n = m.ts.len();
    let slip = c.tick * c.slippage_ticks;
    let mut fills: Vec<Fill> = Vec::new();
    let mut free_from = i64::MIN;
    let mut day = i64::MIN;
    let mut day_count = 0;

    for (k, o) in orders.iter().enumerate() {
        if o.flat_us != day {
            day = o.flat_us;
            day_count = 0;
        }
        if o.ready_us < free_from || day_count >= max_per_day {
            continue;
        }
        let s = o.side as f64;
        let last = o.last_entry_us.min(o.flat_us - 1);

        // Entry
        let mut i = m.ts.partition_point(|&t| t < o.ready_us);
        let mut entry = f64::NAN;
        let mut resting = false;
        while i < n && m.ts[i] <= last {
            if o.limit.is_nan() {
                entry = m.open[i] + s * slip;
                break;
            }
            // Opened through the limit by at least a tick: fill at the open.
            if (o.limit - m.open[i]) * s >= c.tick - EPS {
                entry = m.open[i];
                break;
            }
            // Otherwise price must trade through the limit by a full tick.
            let reach = if s > 0.0 { m.low[i] } else { m.high[i] };
            if (o.limit - reach) * s >= c.tick - EPS {
                entry = o.limit;
                resting = true;
                break;
            }
            i += 1;
        }
        if entry.is_nan() {
            continue;
        }
        day_count += 1;

        let entry_us = m.ts[i];
        let mut worst: f64 = 0.0;
        let mut best: f64 = 0.0;
        let mut signal_us = 0;
        let mut x = exits.partition_point(|e| e.ready_us <= entry_us);
        let mut j = i;
        let (exit_us, raw, slipped, reason) = loop {
            let gap = j > i && m.ts[j] - o.flat_us > 300_000_000;
            if j > i && gap {
                // No trading near the exit time: leave at the last price seen before it.
                break (m.ts[j - 1], m.close[j - 1], true, "time");
            }
            if m.ts[j] >= o.flat_us {
                break (m.ts[j], m.open[j], true, "time");
            }
            let (op, hi, lo) = (m.open[j], m.high[j], m.low[j]);
            // A limit filled inside this bar was not open yet at the bar's open.
            let at_open = !(resting && j == i);
            if at_open {
                if !o.stop.is_nan() && (op - o.stop) * s <= 0.0 {
                    break (m.ts[j], op, true, "stop");
                }
                if !o.target.is_nan() && (op - o.target) * s >= 0.0 {
                    break (m.ts[j], op, true, "target");
                }
            }
            if j > i {
                let mut hit = false;
                while x < exits.len() && exits[x].ready_us <= m.ts[j] {
                    if !hit && (exits[x].side == 0 || exits[x].side == o.side) {
                        hit = true;
                        signal_us = exits[x].ready_us;
                    }
                    x += 1;
                }
                if hit {
                    break (m.ts[j], op, true, "signal");
                }
            }
            let (bad, good) = if s > 0.0 { (lo, hi) } else { (hi, lo) };
            if !o.stop.is_nan() && (bad - o.stop) * s <= 0.0 {
                break (m.ts[j], o.stop, true, "stop");
            }
            worst = worst.min((bad - entry) * s);
            if at_open && !o.target.is_nan() && (good - o.target) * s >= c.tick - EPS {
                break (m.ts[j], o.target, false, "target");
            }
            if at_open {
                best = best.max((good - entry) * s);
            }
            j += 1;
            if j == n {
                break (m.ts[n - 1], m.close[n - 1], true, "data_end");
            }
        };

        let exit = if slipped { raw - s * slip } else { raw };
        let points = (exit - entry) * s;
        fills.push(Fill {
            order: k,
            entry_us,
            exit_us,
            entry_price: entry,
            exit_price: exit,
            reason,
            pnl: points * c.point_value - c.commission,
            mae: worst.min(points) * c.point_value,
            mfe: best.max(points) * c.point_value,
        });
        // A signal exit frees the account at once, so the same bar close can reverse the
        // position. Other exits happen inside a minute, so the next signal comes after it.
        free_from = if reason == "signal" { signal_us } else { exit_us + 1 };
    }
    fills
}
