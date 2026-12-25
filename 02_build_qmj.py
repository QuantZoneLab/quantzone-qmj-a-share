import argparse
from collections import deque

import numpy as np
import pandas as pd

from qmj import CACHE, END, FIN, MARKET, OUT, PROF, demo, eligible, score, targets


def beta(close, index):
    r = close.tail(253).pct_change(fill_method=None).iloc[1:].to_numpy()
    b = index.reindex(close.index[-253:]).pct_change(fill_method=None).iloc[1:].to_numpy()
    if len(b) != 252 or not np.isfinite(b).all():
        raise ValueError("沪深300历史窗口不完整")
    valid = np.isfinite(r)
    n = valid.sum(axis=0)
    paired = np.where(valid, b[:, None], 0.)
    center = paired.sum(axis=0) / np.maximum(n, 1)
    diff = np.where(valid, paired - center, 0.)
    numerator = (diff * np.where(valid, r, 0.)).sum(axis=0)
    denom = (diff ** 2).sum(axis=0)
    return pd.Series(np.divide(numerator, denom, out=np.full(len(n), np.nan),
                               where=(n >= 120) & (denom > 0)), index=close.columns)


def snapshots():
    calendar = pd.read_csv(CACHE / "calendar.csv", dtype=str).date
    ends = calendar[~calendar.str[:6].duplicated(keep="last") & (calendar.str[:6] < END[:6])]
    roe = deque(maxlen=20)
    for day in ends[ends < "20161201"]:
        if day[4:6] in ("03", "06", "09", "12"):
            roe.append(pd.read_parquet(CACHE / f"roe_{day}.parquet").loc[day, PROF[0]])
    index = pd.read_parquet(CACHE / "index.parquet")["000300.XSHG"]
    history = pd.DataFrame()
    volume = pd.DataFrame()
    age = pd.Series(dtype=float)
    days = calendar[calendar >= "20151201"]
    for period, dates in days.groupby(pd.to_datetime(days).dt.to_period("Q")):
        daily = pd.read_parquet(CACHE / f"market_{period}.parquet").sort_index()
        close, amount, normal = (daily[k].unstack() for k in MARKET)
        close = close.where(close > 0)
        if list(close.index) != dates.tolist():
            raise ValueError(f"{period} 行情日期缺失")
        for month, current in close.groupby(close.index.str[:6]):
            day = current.index[-1]
            age = age.add(current.count(), fill_value=0)
            history = pd.concat([history, current]).tail(253)
            volume = pd.concat([volume, amount.loc[current.index]]).tail(20)
            if month < "201612" or month >= END[:6]:
                continue
            frame = pd.concat([pd.read_parquet(CACHE / f"fin_{day}_{i}.parquet").loc[day]
                               for i in (0, 15)], axis=1)[FIN].replace([np.inf, -np.inf], np.nan)
            if month[-2:] in ("03", "06", "09", "12"):
                roe.append(frame[PROF[0]])
            if len(volume) != 20:
                raise ValueError("成交额窗口不足")
            sample, counts = eligible(frame, current.loc[day], volume.mean(skipna=False),
                                      normal.loc[day], age.reindex(close.columns))
            sample["BAB"] = beta(history, index)
            earnings = pd.concat(list(roe), axis=1)
            sample["EVOL"] = earnings.std(axis=1).where(earnings.count(axis=1) >= 8)
            yield day, sample, counts, current.loc[day]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    weights, diagnostic, coverage, slices = {}, {}, {}, {}
    for day, sample, counts, close in snapshots():
        scores = score(sample)
        cov = pd.concat([sample, scores], axis=1).notna().mean()
        if cov.min() < .40:
            raise SystemExit(f"停下待确认 {day} {cov[cov < .40].to_dict()}")
        diagnostic[day], coverage[day] = counts, cov
        weights[day] = targets(scores, sample)
        if day.startswith("2025"):
            # 只保留当期样本内的秩，收益在选样后单独附加。
            if slices:
                prev = slices[next(reversed(slices))]
                prev["next_return"] = close.reindex(prev.index) / prev.pop("start_price") - 1
            part = sample.sample(n=60, random_state=int(day)).rank()
            part["start_price"] = close.reindex(part.index)
            slices[day] = part
        if day[4:6] == "12":
            print(day, len(sample), "最低覆盖", cov.idxmin(), round(cov.min(), 4), flush=True)
    if len(weights) != 120 or len(slices) != 12:
        raise ValueError("信号月数不完整")
    slices[next(reversed(slices))].pop("start_price")
    for part in slices.values():
        part.index = [f"S{i:03}" for i in range(len(part))]
    pd.concat(slices, names=["date", "code"]).to_csv(CACHE / "monthly.csv.gz", float_format="%.8g")
    pd.concat(weights, names=["date", "ukey"]).to_parquet(CACHE / "weights.parquet")
    for key, table in (("pool", diagnostic), ("coverage", coverage)):
        df = pd.DataFrame(table).T.rename_axis("signal")
        df.to_csv(OUT / f"{key}_monthly.csv")
        year = (pd.to_datetime(df.index) + pd.offsets.MonthBegin()).year
        annual = df.groupby(year).mean()
        if key == "pool":
            annual["pool_median"] = df.pool.groupby(year).median()
        annual.rename_axis("year").to_csv(OUT / f"{key}_annual.csv")
        print(annual[["pool", "pool_median"] if key == "pool" else ["QMJ_Only", "QMJ_5Y"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    demo() if parser.parse_args().demo else build()
