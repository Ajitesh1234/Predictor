"""
Three checks on the model itself, on the honest "members only" data.

1. Look-ahead: rebuild the inputs using data only up to a past date. If an input
   had peeked into the future, the rebuilt value would differ.
2. Scrambled answers: train on shuffled, meaningless results. A sound pipeline
   then finds nothing. If it still "makes money", information is leaking.
3. X-ray: which of the inputs does the ranking rely on?

Nothing is saved over, no setting is changed and it does NOT touch the live system.
Run from the repo folder:   python research/model_checks.py   (about 15 minutes)
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import features as ft_live  # noqa: E402
import members_only as mo  # noqa: E402
from cv_splitter import PurgedWalkForwardSplit  # noqa: E402

nr, ft = mo.nr, mo.ft
REPORT = Path(__file__).resolve().parent / "model_check_results.txt"
SHUFFLES, SEED = 3, 42
COLUMNS = [f"{c}_cs" for c in ft.FEATURE_COLUMNS]


def lookahead(df, days=6):
    """Share of rebuilt input values equal to the stored ones, per input."""
    dates = np.sort(df["date"].unique())
    chosen = dates[np.linspace(len(dates) * 0.3, len(dates) - 1, days).astype(int)]
    same = {c: [] for c in ft.FEATURE_COLUMNS}
    for day in chosen:
        past = df.loc[df["date"] <= day, ["date", "ticker", "close", "volume"]]
        past = past[past["date"] > pd.Timestamp(day) - pd.DateOffset(years=2)]
        built = ft_live.compute_momentum_features(past)
        built = ft_live.compute_volatility_features(built)
        built = ft_live.compute_rolling_beta(built, benchmark_ticker="SPY")
        built = ft_live.compute_technical_features(built)
        now = built[built["date"] == day].set_index("ticker")
        stored = df[df["date"] == day].set_index("ticker")
        for c in same:
            a, b = stored[c].align(now[c], join="inner")
            ok = a.notna() & b.notna()
            same[c] += list(np.isclose(a[ok], b[ok], rtol=1e-3, atol=1e-4))
    return {c: float(np.mean(v)) if v else np.nan for c, v in same.items()}


def folds(data, label="label_rank"):
    """(model, test rows) per walk-forward fold, with train_model.py's settings."""
    splitter = PurgedWalkForwardSplit(n_splits=5, label_horizon_days=10, embargo_days=10)
    for train_idx, test_idx in splitter.split(data["date"]):
        train = data.iloc[train_idx]
        model = lgb.LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05,
                               num_leaves=31, min_child_samples=50, random_state=SEED, verbose=-1)
        model.fit(train[COLUMNS], pd.qcut(train[label], 5, labels=False, duplicates="drop"),
                  group=train.groupby("date").size().values)
        yield model, data.iloc[test_idx].copy()


def daily_ic(frame, score):
    return np.mean([g[score].rank().corr(g["actual_forward_return"].rank())
                    for _, g in frame.groupby("date") if len(g) >= 50])


def xray(data, keys):
    """Ranking accuracy lost when one input is shuffled, plus each input on its own."""
    rng = np.random.default_rng(SEED)
    base, shuffled, preds = [], {c: [] for c in COLUMNS}, []
    for model, test in folds(data):
        test["predicted_score"] = model.predict(test[COLUMNS])
        preds.append(test[["date", "ticker", "predicted_score", "actual_forward_return"] + COLUMNS])
        scored = test.merge(keys, on=["date", "ticker"])
        base.append(daily_ic(scored, "predicted_score"))
        for c in COLUMNS:
            broken = scored.copy()
            broken[c] = broken.groupby("date")[c].transform(lambda s: rng.permutation(s.to_numpy()))
            broken["predicted_score"] = model.predict(broken[COLUMNS])
            shuffled[c].append(daily_ic(broken, "predicted_score"))
    pred = pd.concat(preds).merge(keys, on=["date", "ticker"])
    rows = {}
    for c in COLUMNS:
        follows = np.mean([g["predicted_score"].rank().corr(g[c].rank()) for _, g in pred.groupby("date")])
        rows[c[:-3]] = {"lost": float(np.mean(base) - np.mean(shuffled[c])),
                        "alone": float(daily_ic(pred, c)), "follows": float(follows)}
    return pred, pd.DataFrame.from_dict(rows, orient="index").sort_values("lost", ascending=False)


def scrambled(data, keys, times=SHUFFLES):
    """Results of models trained on answers shuffled within each date."""
    out = []
    for i in range(times):
        print(f"  scrambled run {i + 1}/{times}...")
        rng = np.random.default_rng(SEED + i)
        fake = data.copy()
        fake["label_rank"] = fake.groupby("date")["label_rank"].transform(lambda s: rng.permutation(s.to_numpy()))
        pred = pd.concat([test.assign(predicted_score=model.predict(test[COLUMNS])) for model, test in folds(fake)])
        out.append(mo.measures(pred[["date", "ticker", "predicted_score", "actual_forward_return"]]
                               .merge(keys, on=["date", "ticker"])))
    return out


def main():
    saved, _ = nr.load_inputs()
    saved["date"] = pd.to_datetime(saved["date"]).astype("datetime64[ns]")
    keys = saved[["date", "ticker"]]
    df = pd.read_parquet(nr.ROOT / "data" / "features_dataset.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

    print("1/3 Look-ahead check...")
    lines = ["1. LOOK-AHEAD CHECK (share of inputs rebuilt identically from past data only)",
             "   " + ", ".join(f"{c} {v:.1%}" for c, v in lookahead(df).items())]

    df = ft.build_forward_return_labels(df, price_col="close", horizon_days=10)
    data = mo.restrict_for_training(df, mo.join_dates())
    data = data.dropna(subset=["actual_forward_return", "label_rank"] + COLUMNS)
    data = data.sort_values(["date", "ticker"]).reset_index(drop=True)

    print("2/3 X-ray (a few minutes)...")
    pred, table = xray(data, keys)
    real = mo.measures(pred[["date", "ticker", "predicted_score", "actual_forward_return"]])
    print("3/3 Scrambled answers...")
    fakes = scrambled(data, keys)

    lines += ["", "2. SCRAMBLED ANSWERS (members only, 10 bps)", f"{'':<22}{'rank IC':>9}{'L/S Sharpe':>12}",
              f"{'real answers':<22}{real['ic']:>9.4f}{real['sharpe']:>12.2f}"]
    lines += [f"{f'scrambled run {i + 1}':<22}{m['ic']:>9.4f}{m['sharpe']:>12.2f}" for i, m in enumerate(fakes)]
    lines += ["", "3. X-RAY (members only)",
              f"{'input':<18}{'IC lost if shuffled':>21}{'IC on its own':>15}{'model follows it':>18}"]
    for name, r in table.iterrows():
        lines.append(f"{name:<18}{r['lost']:>21.4f}{r['alone']:>15.4f}{r['follows']:>18.2f}")
    lines += ["'model follows it': 1 = same order as that input, -1 = opposite order, 0 = unrelated.",
              "EXPLORATORY ONLY: reused period; departed companies mostly missing."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
