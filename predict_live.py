"""Generate a Numerai Classic v6.0 submission from the saved team ensemble."""

import argparse
import ctypes
import sys
import sysconfig
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from numerapi import NumerAPI


def cached_file(api, directory, name, number):
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        api.download_dataset("v6.0/" + name, str(partial), round_num=number)
        partial.replace(path)
    return path


def load_model(path):
    # On macOS, LightGBM can use the OpenMP library bundled with scikit-learn.
    if sys.platform == "darwin":
        omp = Path(sysconfig.get_paths()["purelib"]) / "sklearn/.dylibs/libomp.dylib"
        if omp.exists():
            ctypes.CDLL(str(omp))
    return joblib.load(path)


def predict_round(live, template, state):
    """Combine within-round ranks and preserve the template's ticker order."""
    model = state["model"]
    stock = "numerai_ticker"
    if "date" in live and live["date"].nunique(dropna=False) != 1:
        raise ValueError("Expected one live date")
    if live[stock].isna().any() or not live[stock].is_unique:
        raise ValueError("Invalid live ticker keys")
    live = live.copy(deep=False)
    live["country_code"] = (
        live["feature_country"].map(model["mapping"]).fillna(-1).astype("int16")
    )
    signal = np.zeros(len(live))
    for component, weight in state["weights"].items():
        if component == "ticker":
            raw = live[stock].map(model["ticker"]).fillna(0).to_numpy()
        else:
            columns, fitted = model["models"][component]
            x = pa.Table.from_pandas(live[columns], preserve_index=False)
            raw = fitted.predict(x, num_threads=4)
        signal += weight * pd.Series(raw).rank(method="average", pct=True).to_numpy()
    values = set(template.columns) & {"signal", "prediction"}
    if len(values) != 1:
        raise ValueError("Expected one signal or prediction column")
    value = values.pop()
    template = template.copy()
    if (
        set(template.columns) != {stock, value}
        or not template[stock].is_unique
        or set(template[stock]) != set(live[stock])
    ):
        raise ValueError("Template keys do not match live keys")
    template[value] = template[stock].map(pd.Series(signal, index=live[stock]))
    if not template[value].between(0, 1).all() or template[value].nunique() < 2:
        raise ValueError("Invalid submission values")
    return template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round", type=int, help="Defaults to the current Classic round"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "numerai_model.joblib",
    )
    parser.add_argument("--cache", type=Path, default=Path("numerai_live"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    api = NumerAPI()
    number = args.round if args.round is not None else api.get_current_round()
    if number is None:
        raise RuntimeError("API did not return a round number.")
    directory = args.cache / str(number)
    live = pd.read_parquet(cached_file(api, directory, "live.parquet", number))
    template = pd.read_csv(
        cached_file(api, directory, "live_example_preds.csv", number)
    )
    template = predict_round(live, template, load_model(args.model))
    output = args.output or Path(f"submission_round_{number}.csv")
    template.to_csv(output, index=False)
    print(f"Round {number}, {len(template):,} tickers: {output}")


if __name__ == "__main__":
    main()
