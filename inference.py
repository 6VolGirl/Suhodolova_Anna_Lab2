"""Предсказание цены аренды на сырой тестовой выборке.

Запуск из корня репозитория:
    python inference.py
    python inference.py --input data/interim/test.csv --model models/best_model.joblib --output results

Скрипт читает СЫРОЙ файл, приводит типы тем же кодом, что и ноутбук 01, и передаёт данные в сохранённый Pipeline:
заполнение пропусков (ноутбук 01) -> признаки и модель (ноутбук 02).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.config import FEATURES, ID_COLS, TARGET
from modules.data_io import read_raw

ROOT = Path(__file__).resolve().parent


def regression_metrics(y_true, y_pred):
    """R², MAE и RMSE в рублях, медианная ошибка в % от цены."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MdAPE_%": float(np.median(np.abs(y_true - y_pred) / y_true) * 100),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Прогноз цены аренды по сырому файлу")
    parser.add_argument("--input", default=ROOT / "data" / "interim" / "test.csv", help="сырой CSV (как в data/raw)")
    parser.add_argument("--model", default=ROOT / "models" / "best_model.joblib", help="сохранённый Pipeline")
    parser.add_argument("--info", default=ROOT / "models" / "model_info.json", help="описание модели")
    parser.add_argument("--output", default=ROOT / "results", help="папка для predictions.csv и metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    info = json.loads(Path(args.info).read_text(encoding="utf-8")) if Path(args.info).exists() else {}
    if info.get("sklearn") and info["sklearn"] != sklearn.__version__:
        print(f"Предупреждение: модель обучена в scikit-learn {info['sklearn']}, сейчас {sklearn.__version__}")

    df = read_raw(args.input)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"В файле {args.input} нет столбцов: {missing}")
    X = df[FEATURES]

    model = joblib.load(args.model)
    pred = model.predict(X)

    result = df[[c for c in ID_COLS if c in df.columns]].copy()
    result["predicted_rent_rub"] = np.round(pred, 0)

    if TARGET in df.columns and df[TARGET].notna().all():
        y = df[TARGET].astype(float)
        result[TARGET] = y
        result["error"] = y - pred

        metrics = {"n_rows": int(len(y)), **regression_metrics(y, pred)}
        limit = info.get("high_rent_limit")
        if limit:   # дополнительно: те же метрики без аномально дорогих объявлений (порог посчитан по train)
            keep = (y <= limit).to_numpy()
            metrics["without_high_rent"] = {"n_rows": int(keep.sum()), **regression_metrics(y[keep], pred[keep])}
        (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Строк: {metrics['n_rows']}")
        print(f"R2 = {metrics['R2']:.4f} | MAE = {metrics['MAE']:,.0f} руб. | RMSE = {metrics['RMSE']:,.0f} руб.")
        if "without_high_rent" in metrics:
            m = metrics["without_high_rent"]
            print(f"Без high_rent ({m['n_rows']} строк): R2 = {m['R2']:.4f} | MAE = {m['MAE']:,.0f} руб. | RMSE = {m['RMSE']:,.0f} руб.")

    result.to_csv(output / "predictions.csv", index=False, encoding="utf-8")
    print(f"Прогнозы сохранены: {output / 'predictions.csv'}")


if __name__ == "__main__":
    main()