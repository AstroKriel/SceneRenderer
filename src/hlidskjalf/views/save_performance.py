## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import csv

from collections.abc import Mapping
from pathlib import Path
from typing import TypeAlias

##
## === TYPE ALIASES
##

## `None` leaves the cell empty, for what has not been measured yet
PerformanceValue: TypeAlias = float | int | str | None

##
## === GLOBAL PARAMS
##

MIN_SECONDS_BETWEEN_ROWS: float = 1.0

##
## === TIME SERIES
##


class PerformanceFile:
    """A `.csv` file that gets a row of measurements about once per second; each row is on disk at once, so a crash loses nothing."""

    def __init__(
        self,
        file_path: Path,
    ) -> None:
        self.file_path: Path = file_path
        self._last_row_seconds: float | None = None

    def add_row(
        self,
        values: Mapping[str, PerformanceValue],
        *,
        elapsed_seconds: float,
    ) -> None:
        """Save `values`, by column name, unless the last row is too recent; the first row replaces a file that is already there."""
        if self._last_row_seconds is None:
            self.file_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            self._write_row(["elapsed_s", *values], file_mode="w")
        elif elapsed_seconds - self._last_row_seconds < MIN_SECONDS_BETWEEN_ROWS:
            return
        self._write_row([_round_value(elapsed_seconds), *map(_round_value, values.values())], file_mode="a")
        self._last_row_seconds = elapsed_seconds

    def _write_row(
        self,
        row: list[PerformanceValue],
        *,
        file_mode: str,
    ) -> None:
        with self.file_path.open(
            file_mode,
            encoding="utf-8",
            newline="",
        ) as file:
            csv.writer(file).writerow(row)


def _round_value(
    value: PerformanceValue,
) -> PerformanceValue:
    if isinstance(value, float):
        return round(value, 3)
    else:
        return value


## } MODULE
