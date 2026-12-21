"""Keep spreadsheet text inert at the export boundary, preserving internal values."""

from pathlib import Path
import unicodedata

import pandas as pd


def _cell(value):
    if isinstance(value, str) and value and (
        value[0] in "=+-@" or value[0].isspace() or unicodedata.category(value[0]) in {"Cc", "Cf"}
    ):
        return "'" + value
    return value


def write_report(frame: pd.DataFrame, path: Path) -> None:
    output = frame.copy()
    for name in output:
        if not pd.api.types.is_numeric_dtype(output[name]):
            output[name] = output[name].map(_cell)
    output.rename(columns=_cell).to_csv(path, index=False, lineterminator="\r\n")
