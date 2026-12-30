//! Order simulation: stops, targets, session exits and costs.
//!
//! Works from 1-minute bars. With a tick file as well, every minute in which an order, stop,
//! target or cancel level is reached is replayed tick by tick. Without one, or when a bar
//! still leaves the order of events unknown, the worse outcome is assumed.

use crate::scid::ScidFile;

const MINUTE: i64 = 60_000_000;

pub struct Minutes<'a> {
    pub ts: &'a [i64],
    pub open: &'a [f64],
    pub high: &'a [f64],
    pub low: &'a [f64],
    pub close: &'a [f64],
    /// The file the bars were built from
    pub ticks: Option<&'a ScidFile>,
}

/// A step of the simulation: a whole minute, or one record of the tick file. For a tick,
/// all four prices are the same.
#[derive(Clone, Copy)]
struct Step {
    ts: i64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
}

impl Minutes<'_> {
    /// Puts minute `i` into `out`, as one step per record if `detail` is set and there is a tick
    /// file. Returns whether all of them are real ticks.
    fn steps(&self, i: usize, detail: bool, out: &mut Vec<Step>) -> Result<bool, String> {
        out.clear();
        let whole = Step {
            ts: self.ts[i],
            open: self.open[i],
            high: self.high[i],
            low: self.low[i],
            close: self.close[i],
        };
        let Some(file) = self.ticks.filter(|_| detail) else {
            out.push(whole);
            return Ok(false);
        };
        // Same rules as aggregate_bars, so the records are exactly those in the minute bar.
        let mut real_ticks = true;
        let mut now = whole.ts;
        for k in file.first_at(whole.ts)..file.num_records {
            let tick = file.tick(k);
            if tick.price <= 0.0 {
                continue;
            }
            if tick.timestamp_us >= whole.ts + MINUTE {
                break;
            }
            now = now.max(tick.timestamp_us);
            let (open, high, low, close) = if file.is_bar_record(k) {
                real_ticks = false;
                file.ohlc(k)
            } else {
                (tick.price, tick.price, tick.price, tick.price)
            };
            out.push(Step { ts: now, open, high, low, close });
        }
        let high = out.iter().fold(f64::MIN, |a, s| a.max(s.high));
        let low = out.iter().fold(f64::MAX, |a, s| a.min(s.low));
        let ends = out.first().zip(out.last()).map(|(a, b)| (a.open, b.close));
        if ends != Some((whole.open, whole.close)) || high != whole.high || low != whole.low {
            return Err(format!(
                "The tick file does not match the minute bar at {} (Unix seconds)",
                whole.ts / 1_000_000
            ));
        }
        Ok(real_ticks)
    }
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
    /// Buy or sell once price trades at this level (a stop entry). With a limit as well,
    /// the limit order only starts waiting once the trigger has traded.
    pub trigger: f64,
    pub limit: f64,
    pub stop: f64,
    pub target: f64,
    /// The unfilled order is cancelled once price trades at or below / at or above these.
    pub cancel_low: f64,
    pub cancel_high: f64,
    /// Only starts waiting once a trade that day has been stopped out. The cancel levels
    /// already count from `ready_us`.
    pub after_stop: bool,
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
    /// Whether ticks decided both the entry and the exit
    pub on_ticks: bool,
}

const EPS: f64 = 1e-9;

struct Entry {
    bar: usize,
    /// Position within the minute's steps
    step: usize,
    price: f64,
    /// Filled inside the step rather than at its open
    inside: bool,
}

/// Where the order fills if nothing else is open and it starts waiting at `from`.
fn find_entry(m: &Minutes, o: &Order, from: i64, c: &Costs) -> Result<Option<Entry>, String> {
    let s = o.side as f64;
    let slip = c.tick * c.slippage_ticks;
    let last = o.last_entry_us.min(o.flat_us - 1);
    let ready = m.ts.partition_point(|&t| t < o.ready_us);
    let first = m.ts.partition_point(|&t| t < o.ready_us.max(from));
    // NaN levels never compare true.
    let cancelled = |low: f64, high: f64| low <= o.cancel_low || high >= o.cancel_high;
    if (ready..first).any(|i| cancelled(m.low[i], m.high[i])) {
        return Ok(None);
    }
    let through = |price: f64| (o.limit - price) * s >= c.tick - EPS;
    let mut triggered = o.trigger.is_nan();
    let mut steps = Vec::new();
    // Whether the order was already waiting in the step before
    let mut waiting = false;

    for i in first..m.ts.len() {
        if m.ts[i] > last {
            break;
        }
        let (toward, away) = if s > 0.0 { (m.high[i], m.low[i]) } else { (m.low[i], m.high[i]) };
        let reached = if triggered {
            o.limit.is_nan() || through(away)
        } else {
            (toward - o.trigger) * s >= 0.0
        };
        m.steps(i, reached || cancelled(m.low[i], m.high[i]), &mut steps)?;
        // A trigger reached inside the minute starts the limit order on the next one.
        let mut live = triggered;
        for (n, x) in steps.iter().enumerate() {
            let entry = |price: f64, inside: bool| Ok(Some(Entry { bar: i, step: n, price, inside }));
            let (toward, away) = if s > 0.0 { (x.high, x.low) } else { (x.low, x.high) };
            if !triggered && (x.open - o.trigger) * s >= 0.0 {
                triggered = true;
                live = n == 0 || o.limit.is_nan();
            }
            if live {
                if o.limit.is_nan() {
                    return entry(x.open + s * slip, false);
                }
                // Already through the limit: fill at the open. On ticks this only applies when
                // the order starts waiting. After that it fills at its own price.
                if through(x.open) {
                    let resting = m.ticks.is_some() && waiting;
                    return entry(if resting { o.limit } else { x.open }, false);
                }
            }
            if cancelled(x.open, x.open) {
                return Ok(None);
            }
            if live {
                // Price must trade through the limit by a full tick.
                if through(away) {
                    return entry(o.limit, true);
                }
            } else if !triggered && (toward - o.trigger) * s >= 0.0 {
                if o.limit.is_nan() {
                    return entry(o.trigger + s * slip, true);
                }
                triggered = true;
            }
            if cancelled(x.low, x.high) {
                return Ok(None);
            }
            waiting = live;
        }
    }
    Ok(None)
}

/// Runs orders with at most one open position and `max_per_day` entries per `flat_us` value.
/// Several orders can wait at once: the first to fill opens the position, and the others
/// are cancelled. Orders that arrive while a position is open are dropped. `after_stop` orders
/// are the exception: they wait for a stop-out and can then open the next trade.
pub fn simulate(
    m: &Minutes,
    orders: &[Order],
    exits: &[Exit],
    c: &Costs,
    max_per_day: usize,
) -> Result<Vec<Fill>, String> {
    let mut fills: Vec<Fill> = Vec::new();
    let mut free_from = i64::MIN;
    let mut start = 0;
    while start < orders.len() {
        let day = orders[start].flat_us;
        let end = start + orders[start..].iter().take_while(|o| o.flat_us == day).count();
        let day_fills = fills.len();
        for _ in 0..max_per_day {
            let stopped = fills.len() > day_fills && fills[fills.len() - 1].reason == "stop";
            // Earliest fill. A fill at a step's open comes before one inside it.
            let mut first: Vec<(usize, Entry)> = Vec::new();
            for (k, o) in orders.iter().enumerate().take(end).skip(start) {
                let allowed = if o.after_stop { stopped } else { o.ready_us >= free_from };
                if !allowed || fills[day_fills..].iter().any(|f| f.order == k) {
                    continue;
                }
                if first.first().is_some_and(|(_, e)| o.ready_us > m.ts[e.bar]) {
                    break;
                }
                if let Some(e) = find_entry(m, o, free_from, c)? {
                    match first.first().map(|(_, f)| (e.bar, e.step, e.inside).cmp(&(f.bar, f.step, f.inside))) {
                        Some(std::cmp::Ordering::Greater) => {}
                        Some(std::cmp::Ordering::Equal) => first.push((k, e)),
                        _ => first = vec![(k, e)],
                    }
                }
            }
            if first.is_empty() {
                break;
            }
            // Two orders filling together: which came first is unknown, so keep the worse result.
            let outcomes: Result<Vec<_>, String> =
                first.iter().map(|(k, e)| hold(m, &orders[*k], *k, e, exits, c)).collect();
            let (fill, free) = outcomes?
                .into_iter()
                .min_by(|a, b| a.0.pnl.total_cmp(&b.0.pnl))
                .unwrap();
            fills.push(fill);
            free_from = free;
        }
        start = end;
    }
    Ok(fills)
}

/// Follows a filled order to its exit. Also returns when the next order may arrive.
fn hold(m: &Minutes, o: &Order, k: usize, e: &Entry, exits: &[Exit], c: &Costs) -> Result<(Fill, i64), String> {
    let n = m.ts.len();
    let s = o.side as f64;
    let slip = c.tick * c.slippage_ticks;
    let (i, entry) = (e.bar, e.price);

    let mut steps = Vec::new();
    // The entry was found in this minute's detailed steps, so they are needed again here.
    let mut on_ticks = m.steps(i, true, &mut steps)?;
    let entry_us = steps[e.step].ts;
    let mut worst: f64 = 0.0;
    let mut best: f64 = 0.0;
    let mut signal_us = 0;
    let mut x = exits.partition_point(|e| e.ready_us <= m.ts[i]);
    let mut j = i;
    let (exit_us, raw, slipped, reason) = 'exit: loop {
        if j > i {
            if m.ts[j] - o.flat_us > 300_000_000 {
                // No trading near the exit time: leave at the last price seen before it.
                break (m.ts[j - 1], m.close[j - 1], true, "time");
            }
            let (bad, good) = if s > 0.0 { (m.low[j], m.high[j]) } else { (m.high[j], m.low[j]) };
            let reached = (bad - o.stop) * s <= 0.0 || (good - o.target) * s >= 0.0;
            // From the exit time on, only the minute's open matters.
            let detail = reached && m.ts[j] < o.flat_us;
            let real = m.steps(j, detail, &mut steps)?;
            on_ticks &= real || !detail;
        }
        if m.ts[j] >= o.flat_us {
            break (m.ts[j], m.open[j], true, "time");
        }
        let skip = if j == i { e.step } else { 0 };
        for (n, b) in steps.iter().enumerate().skip(skip) {
            let entered = j == i && n == e.step;
            // An order filled inside this step was not open yet at its open.
            let at_open = !(e.inside && entered);
            if at_open {
                if (b.open - o.stop) * s <= 0.0 {
                    break 'exit (b.ts, b.open, true, "stop");
                }
                let beyond = (b.open - o.target) * s;
                if m.ticks.is_some() && !entered {
                    // The target order was already waiting, so it fills at its own price.
                    if beyond >= c.tick - EPS {
                        break 'exit (b.ts, o.target, false, "target");
                    }
                } else if beyond >= 0.0 {
                    break 'exit (b.ts, b.open, true, "target");
                }
            }
            if j > i && n == 0 {
                let mut hit = false;
                while x < exits.len() && exits[x].ready_us <= m.ts[j] {
                    if !hit && (exits[x].side == 0 || exits[x].side == o.side) {
                        hit = true;
                        signal_us = exits[x].ready_us;
                    }
                    x += 1;
                }
                if hit {
                    break 'exit (b.ts, b.open, true, "signal");
                }
            }
            let (bad, good) = if s > 0.0 { (b.low, b.high) } else { (b.high, b.low) };
            if (bad - o.stop) * s <= 0.0 {
                break 'exit (b.ts, o.stop, true, "stop");
            }
            worst = worst.min((bad - entry) * s);
            if at_open && (good - o.target) * s >= c.tick - EPS {
                break 'exit (b.ts, o.target, false, "target");
            }
            if at_open {
                best = best.max((good - entry) * s);
            }
        }
        j += 1;
        if j == n {
            break (m.ts[n - 1], m.close[n - 1], true, "data_end");
        }
    };

    let exit = if slipped { raw - s * slip } else { raw };
    let points = (exit - entry) * s;
    let fill = Fill {
        order: k,
        entry_us,
        exit_us,
        entry_price: entry,
        exit_price: exit,
        reason,
        pnl: points * c.point_value - c.commission,
        mae: worst.min(points) * c.point_value,
        mfe: best.max(points) * c.point_value,
        on_ticks,
    };
    // A signal exit frees the account at once, so the same bar close can reverse the
    // position. Other exits happen inside a minute, so the next order comes after it.
    let free = if reason == "signal" { signal_us } else { exit_us - exit_us.rem_euclid(MINUTE) + MINUTE };
    Ok((fill, free))
}
