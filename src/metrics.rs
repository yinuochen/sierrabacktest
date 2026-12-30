use crate::calendar::session_day;
use crate::position::{Side, Trade};

#[derive(Clone, Debug)]
pub struct BacktestMetrics {
    pub total_pnl: f64,
    pub num_trades: usize,
    pub num_wins: usize,
    pub num_losses: usize,
    pub win_rate: f64,
    pub profit_factor: f64,
    pub avg_win: f64,
    pub avg_loss: f64,
    pub largest_win: f64,
    pub largest_loss: f64,
    pub max_drawdown: f64,
    pub max_drawdown_pct: f64,
    pub sharpe_ratio: f64,
    pub avg_holding_time_secs: f64,
    pub num_long: usize,
    pub num_short: usize,
}

/// Account value over time, one point per bar or tick.
#[derive(Default)]
pub struct Equity {
    pub time_us: Vec<i64>,
    pub close: Vec<f64>,
    /// Lowest value reached within each point
    pub worst: Vec<f64>,
}

impl Equity {
    pub fn push(&mut self, time_us: i64, close: f64, worst: f64) {
        self.time_us.push(time_us);
        self.close.push(close);
        self.worst.push(worst.min(close));
    }
}

/// `max_drawdown_pct` is measured against `initial_capital` plus the profit at the peak.
pub fn compute_metrics(trades: &[Trade], equity: &Equity, initial_capital: f64) -> BacktestMetrics {
    let num_trades = trades.len();
    if num_trades == 0 {
        return BacktestMetrics {
            total_pnl: 0.0,
            num_trades: 0,
            num_wins: 0,
            num_losses: 0,
            win_rate: 0.0,
            profit_factor: 0.0,
            avg_win: 0.0,
            avg_loss: 0.0,
            largest_win: 0.0,
            largest_loss: 0.0,
            max_drawdown: 0.0,
            max_drawdown_pct: 0.0,
            sharpe_ratio: 0.0,
            avg_holding_time_secs: 0.0,
            num_long: 0,
            num_short: 0,
        };
    }

    let total_pnl: f64 = trades.iter().map(|t| t.pnl).sum();
    let mut gross_profit = 0.0_f64;
    let mut gross_loss = 0.0_f64;
    let mut num_wins = 0usize;
    let mut num_losses = 0usize;
    let mut largest_win = 0.0_f64;
    let mut largest_loss = 0.0_f64;
    let mut total_holding_us = 0i64;
    let mut num_long = 0usize;
    let mut num_short = 0usize;

    for t in trades {
        if t.pnl > 0.0 {
            num_wins += 1;
            gross_profit += t.pnl;
            if t.pnl > largest_win {
                largest_win = t.pnl;
            }
        } else if t.pnl < 0.0 {
            num_losses += 1;
            gross_loss += t.pnl.abs();
            if t.pnl < largest_loss {
                largest_loss = t.pnl;
            }
        }
        total_holding_us += t.exit_time_us - t.entry_time_us;
        match t.side {
            Side::Long => num_long += 1,
            Side::Short => num_short += 1,
            _ => {}
        }
    }

    let win_rate = num_wins as f64 / num_trades as f64;
    let profit_factor = if gross_loss > 0.0 {
        gross_profit / gross_loss
    } else if gross_profit > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let avg_win = if num_wins > 0 { gross_profit / num_wins as f64 } else { 0.0 };
    let avg_loss = if num_losses > 0 { -(gross_loss / num_losses as f64) } else { 0.0 };
    let avg_holding_time_secs = (total_holding_us as f64 / num_trades as f64) / 1_000_000.0;

    let (max_drawdown, max_drawdown_pct) = calc_max_drawdown(equity, initial_capital);
    let sharpe_ratio = calc_sharpe(&session_pnls(equity));

    BacktestMetrics {
        total_pnl,
        num_trades,
        num_wins,
        num_losses,
        win_rate,
        profit_factor,
        avg_win,
        avg_loss,
        largest_win,
        largest_loss,
        max_drawdown,
        max_drawdown_pct,
        sharpe_ratio,
        avg_holding_time_secs,
        num_long,
        num_short,
    }
}

fn calc_max_drawdown(equity: &Equity, initial_capital: f64) -> (f64, f64) {
    let mut peak = 0.0_f64;
    let mut max_dd = 0.0_f64;
    let mut max_dd_pct = 0.0_f64;
    for (&close, &worst) in equity.close.iter().zip(&equity.worst) {
        let dd = peak - worst;
        max_dd = max_dd.max(dd);
        max_dd_pct = max_dd_pct.max(dd / (initial_capital + peak));
        peak = peak.max(close);
    }
    (max_dd, max_dd_pct * 100.0)
}

/// Profit per trading session (18:00 to 18:00 Eastern), including sessions with no trades.
fn session_pnls(equity: &Equity) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    let mut day = i64::MIN;
    let mut previous_close = 0.0;
    let mut last = 0.0;
    for (&t, &close) in equity.time_us.iter().zip(&equity.close) {
        let d = session_day(t.div_euclid(1_000_000));
        if d != day {
            if day != i64::MIN {
                out.push(last - previous_close);
                previous_close = last;
            }
            day = d;
        }
        last = close;
    }
    if day != i64::MIN {
        out.push(last - previous_close);
    }
    out
}

/// Annualized from daily profit, 252 trading days a year.
fn calc_sharpe(daily: &[f64]) -> f64 {
    if daily.len() < 2 {
        return 0.0;
    }
    let n = daily.len() as f64;
    let mean = daily.iter().sum::<f64>() / n;
    let var = daily.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    if var == 0.0 {
        return 0.0;
    }
    mean / var.sqrt() * 252.0_f64.sqrt()
}
