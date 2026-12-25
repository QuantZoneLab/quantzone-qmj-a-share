import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from qmj import CACHE, END, FIN, MARKET, PROF, START, connect, demo


def request(fn, *args, **kwargs):
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except (qz.QuantError, OSError, httpx.TransportError, pa.ArrowInvalid) as err:
            status = getattr(err, "status_code", None)
            if attempt == 5 or status in (400, 401, 402, 403, 404, 422):
                raise SystemExit(f"{fn.__name__} {type(err).__name__} HTTP {status}") from None
            print(fn.__name__, type(err).__name__, "重试", attempt + 1, flush=True)
            time.sleep(2 ** attempt)


def quota():
    data = request(qz.get_quota)
    return dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                **{k: int(v) for k, v in data.items() if k.endswith("_bytes")})


def save(data, path):
    tmp = path.with_suffix(".part")
    data.to_parquet(tmp)
    tmp.replace(path)


def factors(names, start, end, path):
    if path.exists():
        return pd.read_parquet(path)
    if not 1 <= len(names) <= 15:
        raise ValueError(names)
    frame = request(qz.get_factors, factor=names, start_date=start, end_date=end)
    frame["date"] = pd.to_datetime(frame.date.astype(str)).dt.strftime("%Y%m%d")
    frame["ukey"] = frame.ukey.astype(str).str[:6].str.zfill(6)
    table = frame.pivot(index=["date", "ukey"], columns="factor", values="value").reindex(columns=names)
    save(table, path)
    print(path.name, len(table), flush=True)
    return table


def fetch(pool):
    try:
        data = qz.load_backtest_data()
    except FileNotFoundError:
        qz.prepare_backtest_data()
        data = qz.load_backtest_data()
    idx = data.data["close_price"].index
    if START not in idx or END not in idx:
        raise SystemExit("请更新 SDK 撮合数据，核对起止日")
    print("撮合数据", idx[0], idx[-1], list(data.data), flush=True)
    del data
    calendar = CACHE / "calendar.csv"
    if not calendar.exists():
        dates = request(qz.get_trading_dates, "20120101", END)
        pd.Series(pd.to_datetime(dates).strftime("%Y%m%d"), name="date").to_csv(calendar, index=False)
    days = pd.read_csv(calendar, dtype=str).date
    months = days[~days.str[:6].duplicated(keep="last") & (days.str[:6] < END[:6])]
    if months[months >= "20161201"].iloc[0] != "20161230" or days.iloc[-1] != END:
        raise ValueError("交易日历不完整")
    market_days = days[days >= "20151201"]
    index_path = CACHE / "index.parquet"
    codes = ["000300.XSHG", "000906.XSHG", "000985.XSHG"]
    if not index_path.exists():
        def get_year(item):
            year, group = item
            path = CACHE / f"index_{year}.parquet"
            if not path.exists():
                save(request(qz.get_index_daily, codes, fields=["close"],
                             start_date=group.iloc[0], end_date=group.iloc[-1]), path)
                print(path.name, flush=True)
            return pd.read_parquet(path)
        blocks = list(pool.map(get_year, market_days.groupby(market_days.str[:4])))
        prices = pd.concat(blocks, ignore_index=True)
        prices["date"] = pd.to_datetime(prices.date.astype(str)).dt.strftime("%Y%m%d")
        wide = prices.pivot(index="date", columns="ukey", values="close")
        print(wide.count(), flush=True)
        save(wide, index_path)
    wide = pd.read_parquet(index_path)
    gaps = wide.reindex(index=market_days, columns=codes).isna().any(axis=1)
    for day in gaps[gaps].index:
        data = request(qz.get_index_daily, codes, fields=["close"], start_date=day, end_date=day)
        series = data.set_index("ukey").close.reindex(codes)
        if series.isna().any() or not pd.to_datetime(data.date.astype(str)).dt.strftime("%Y%m%d").eq(day).all():
            raise ValueError(f"{day} 指数行情不可用")
        wide.loc[day] = series
        save(wide.sort_index(), index_path)

    def get_quarter(item):
        period, group = item
        daily = factors(MARKET, group.iloc[0], group.iloc[-1], CACHE / f"market_{period}.parquet")
        if set(daily.index.get_level_values(0)) != set(group):
            raise ValueError(f"{period} 行情日期缺失")
    def get_fin(item):
        day, i = item
        factors(FIN[i:i+15], day, day, CACHE / f"fin_{day}_{i}.parquet")

    def get_roe(day):
        factors(PROF[:1], day, day, CACHE / f"roe_{day}.parquet")

    quarters = list(market_days.groupby(pd.to_datetime(market_days).dt.to_period("Q")))
    list(pool.map(get_quarter, quarters[:5]))
    list(pool.map(get_fin, [(day, i) for day in months[months >= "20161201"] for i in (0, 15)]))
    list(pool.map(get_quarter, quarters[5:]))
    list(pool.map(get_roe, months[months < "20161201"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if parser.parse_args().demo:
        demo()
        raise SystemExit
    import httpx
    import pyarrow as pa

    CACHE.mkdir(parents=True, exist_ok=True)
    qz = connect()
    before = quota()
    print("拉取前", before, flush=True)
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            fetch(pool)
    finally:
        after = quota()
        used = before["available_bytes"] - after["available_bytes"]
        if before["time"][:10] != after["time"][:10]:
            if after["extra_quota_bytes"] == before["extra_quota_bytes"]:
                raise ValueError("跨日且前一日配额可能未耗尽，请按日记录配额")
            used += after["daily_quota_bytes"]
        print("拉取后", after, "配额变化（字节）", used, flush=True)
        with (CACHE / "quota.jsonl").open("a") as out:
            print(json.dumps(dict(before=before, after=after, used=used)), file=out)
