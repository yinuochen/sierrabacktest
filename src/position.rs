#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    Flat,
    Long,
    Short,
}

impl Side {
    pub fn from_signal(signal: i32) -> Result<Side, String> {
        match signal {
            1 => Ok(Side::Long),
            -1 => Ok(Side::Short),
            0 => Ok(Side::Flat),
            other => Err(format!("Invalid signal {other}: use 1, -1 or 0")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Trade {
    pub entry_time_us: i64,
    pub exit_time_us: i64,
    pub side: Side,
    pub entry_price: f64,
    pub exit_price: f64,
    /// Profit after slippage and commission
    pub pnl: f64,
}

/// Tracks one position. Buys fill at `buy_price` and sells at `sell_price`, so the
/// caller decides how slippage or the bid/ask spread is charged.
#[derive(Clone, Debug)]
pub struct PositionTracker {
    pub side: Side,
    pub entry_price: f64,
    pub entry_time_us: i64,
    pub commission: f64,
    pub point_value: f64,
    pub trades: Vec<Trade>,
    pub running_pnl: f64,
}

impl PositionTracker {
    pub fn new(commission: f64, point_value: f64) -> Self {
        PositionTracker {
            side: Side::Flat,
            entry_price: 0.0,
            entry_time_us: 0,
            commission,
            point_value,
            trades: Vec::new(),
            running_pnl: 0.0,
        }
    }

    pub fn move_to(&mut self, desired: Side, buy_price: f64, sell_price: f64, timestamp_us: i64) {
        if desired == self.side {
            return;
        }
        if self.side != Side::Flat {
            let exit_price = if self.side == Side::Long { sell_price } else { buy_price };
            let pnl = self.gross(exit_price) - self.commission;
            self.running_pnl += pnl;
            self.trades.push(Trade {
                entry_time_us: self.entry_time_us,
                exit_time_us: timestamp_us,
                side: self.side,
                entry_price: self.entry_price,
                exit_price,
                pnl,
            });
        }
        self.side = desired;
        if desired != Side::Flat {
            self.entry_price = if desired == Side::Long { buy_price } else { sell_price };
            self.entry_time_us = timestamp_us;
        }
    }

    fn gross(&self, price: f64) -> f64 {
        let diff = price - self.entry_price;
        match self.side {
            Side::Long => diff * self.point_value,
            Side::Short => -diff * self.point_value,
            Side::Flat => 0.0,
        }
    }

    /// Account value with any open position marked at `price`, commission included.
    pub fn equity(&self, price: f64) -> f64 {
        match self.side {
            Side::Flat => self.running_pnl,
            _ => self.running_pnl + self.gross(price) - self.commission,
        }
    }

    /// Lowest account value reached during a bar with this range.
    pub fn worst_equity(&self, high: f64, low: f64) -> f64 {
        self.equity(if self.side == Side::Short { high } else { low })
    }
}
