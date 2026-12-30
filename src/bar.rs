use crate::calendar::session_block_start;
use crate::scid::ScidFile;

#[derive(Clone, Copy, Debug)]
pub struct Bar {
    /// Bar open timestamp (Unix microseconds)
    pub timestamp_us: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: u64,
    pub bid_volume: u64,
    pub ask_volume: u64,
    pub num_trades: u64,
}

/// Bar interval in seconds.
#[derive(Clone, Copy, Debug)]
pub struct BarInterval(pub u64);

impl BarInterval {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "1s" => Ok(BarInterval(1)),
            "5s" => Ok(BarInterval(5)),
            "10s" => Ok(BarInterval(10)),
            "30s" => Ok(BarInterval(30)),
            "1m" => Ok(BarInterval(60)),
            "3m" => Ok(BarInterval(180)),
            "5m" => Ok(BarInterval(300)),
            "15m" => Ok(BarInterval(900)),
            "30m" => Ok(BarInterval(1800)),
            "1h" => Ok(BarInterval(3600)),
            "4h" => Ok(BarInterval(14400)),
            "1d" => Ok(BarInterval(86400)),
            _ => Err(format!("Unknown interval: {s}")),
        }
    }

    /// Return the bar boundary (start of the bar) for a given unix-us timestamp.
    /// 4h and 1d bars are counted from the 18:00 Eastern session open.
    #[inline]
    pub fn bar_start(&self, timestamp_us: i64) -> i64 {
        let secs = timestamp_us.div_euclid(1_000_000);
        let len = self.0 as i64;
        let start = if len > 3600 {
            session_block_start(secs, len)
        } else {
            secs - secs.rem_euclid(len)
        };
        start * 1_000_000
    }
}

/// Aggregate records with `start_us <= timestamp < end_us` into bars.
pub fn aggregate_bars(
    scid: &ScidFile,
    interval: BarInterval,
    start_us: i64,
    end_us: i64,
) -> Vec<Bar> {
    let mut bars: Vec<Bar> = Vec::new();
    // Cached so the boundary is only recomputed when a record leaves the current bar.
    let mut bar_end = i64::MIN;
    let len_us = interval.0 as i64 * 1_000_000;

    for i in 0..scid.num_records {
        let tick = scid.tick(i);
        let ts = tick.timestamp_us;
        if tick.price <= 0.0 || ts < start_us || ts >= end_us {
            continue;
        }
        let (open, high, low, close) = if scid.is_bar_record(i) {
            scid.ohlc(i)
        } else {
            (tick.price, tick.price, tick.price, tick.price)
        };

        // A record stamped slightly earlier than the current bar stays in that bar,
        // so bars never go backwards in time.
        if bars.is_empty() || ts >= bar_end {
            let start = interval.bar_start(ts);
            bar_end = start + len_us;
            bars.push(Bar {
                timestamp_us: start,
                open,
                high,
                low,
                close,
                volume: 0,
                bid_volume: 0,
                ask_volume: 0,
                num_trades: 0,
            });
        }
        let bar = bars.last_mut().unwrap();
        bar.high = bar.high.max(high);
        bar.low = bar.low.min(low);
        bar.close = close;
        bar.volume += tick.volume as u64;
        bar.bid_volume += tick.bid_volume as u64;
        bar.ask_volume += tick.ask_volume as u64;
        bar.num_trades += tick.num_trades as u64;
    }
    bars
}
