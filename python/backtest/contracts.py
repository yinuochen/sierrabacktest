"""Contract details worked out from a Sierra Chart file name such as ESU24_FUT_CME.scid."""
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

POINT_VALUES = {"ES": 50.0, "NQ": 20.0, "MES": 5.0, "MNQ": 2.0}
TICK_SIZE = 0.25
EASTERN = ZoneInfo("America/New_York")
_MONTHS = {"H": 3, "M": 6, "U": 9, "Z": 12}


@dataclass(frozen=True)
class Contract:
    symbol: str
    year: int
    month: int

    @property
    def point_value(self) -> float:
        return POINT_VALUES[self.symbol]

    @property
    def expiry(self) -> date:
        """Third Friday of the contract month."""
        first = date(self.year, self.month, 1)
        return first + timedelta(days=(4 - first.weekday()) % 7 + 14)

    def previous(self) -> "Contract":
        if self.month == 3:
            return Contract(self.symbol, self.year - 1, 12)
        return Contract(self.symbol, self.year, self.month - 3)

    def next(self) -> "Contract":
        if self.month == 12:
            return Contract(self.symbol, self.year + 1, 3)
        return Contract(self.symbol, self.year, self.month + 3)

    def active_dates(self) -> tuple[date, date]:
        """First and last day this is normally the most traded contract.

        Trading moves to the next contract on the Monday of expiry week.
        """
        return (self.previous().expiry - timedelta(days=4), self.expiry - timedelta(days=7))

    def active_window(self) -> tuple[float, float]:
        """active_dates as Unix seconds, from the 18:00 ET session open to 18:00 ET."""
        first, last = self.active_dates()
        at = lambda d: datetime(d.year, d.month, d.day, 18, tzinfo=EASTERN).timestamp()
        return at(first - timedelta(days=1)), at(last)


def parse_contract(path) -> Contract | None:
    """Contract for a file path, or None if the name is not a known ES/NQ contract."""
    m = re.match(r"(MES|MNQ|ES|NQ)([HMUZ])(\d{2})(?!\d)", Path(path).name)
    return Contract(m[1], 2000 + int(m[3]), _MONTHS[m[2]]) if m else None
