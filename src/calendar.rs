//! US Eastern time and CME session boundaries, without a timezone database.

const DAY: i64 = 86_400;
/// CME equity index futures sessions open at 18:00 Eastern.
const SESSION_OPEN: i64 = 18 * 3600;

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn year_of(days: i64) -> i64 {
    let mut y = 1970 + days.div_euclid(366);
    while days_from_civil(y + 1, 1, 1) <= days {
        y += 1;
    }
    y
}

/// Day number of the nth Sunday of a month. 1970-01-01 was a Thursday.
fn nth_sunday(y: i64, m: i64, n: i64) -> i64 {
    let first = days_from_civil(y, m, 1);
    let weekday = (first + 4).rem_euclid(7);
    first + (7 - weekday) % 7 + 7 * (n - 1)
}

/// Seconds to add to UTC to get US Eastern time (rules in force since 2007).
pub fn eastern_offset(utc_secs: i64) -> i64 {
    let y = year_of(utc_secs.div_euclid(DAY));
    let start = nth_sunday(y, 3, 2) * DAY + 7 * 3600;
    let end = nth_sunday(y, 11, 1) * DAY + 6 * 3600;
    if utc_secs >= start && utc_secs < end {
        -4 * 3600
    } else {
        -5 * 3600
    }
}

/// Session number: 18:00 Eastern to 18:00 Eastern counts as one trading day.
pub fn session_day(utc_secs: i64) -> i64 {
    (utc_secs + eastern_offset(utc_secs) - SESSION_OPEN).div_euclid(DAY)
}

/// Start (UTC seconds) of the `len`-second block containing `utc_secs`, counted from
/// the 18:00 Eastern session open.
pub fn session_block_start(utc_secs: i64, len: i64) -> i64 {
    let offset = eastern_offset(utc_secs);
    let local = utc_secs + offset;
    let open = session_day(utc_secs) * DAY + SESSION_OPEN;
    open + (local - open).div_euclid(len) * len - offset
}
