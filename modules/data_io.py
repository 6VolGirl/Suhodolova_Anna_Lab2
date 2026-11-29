"""Чтение сырого CSV так же, как в ноутбуке 01: общий код для ноутбуков и inference.py."""
from pathlib import Path

import pandas as pd

from modules.config import CAT_COLS, FLOAT_COLS, INT_COLS, STR_COLS
from modules.preprocessing import to_num

READ_KW = dict(sep="|", encoding="cp1251")                     # сверить с ячейкой чтения в 01_preparation
NA_VALUES = ["", "NA", "N/A", "nan", "NaN", "null", "None"]    # сверить с ячейкой чтения в 01_preparation


def read_raw(path):
    """Сырой CSV -> таблица с теми же типами, что получались в ноутбуке 01 (всё читаем как текст, затем приводим)."""
    df = pd.read_csv(Path(path), **READ_KW, dtype=str, keep_default_na=False, na_values=NA_VALUES)
    df[STR_COLS] = df[STR_COLS].astype("string")
    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    for c in INT_COLS + FLOAT_COLS:
        df[c] = to_num(df[c])
        if c in INT_COLS and (df[c].dropna() % 1 == 0).all():
            df[c] = df[c].astype("Int64")
    return df