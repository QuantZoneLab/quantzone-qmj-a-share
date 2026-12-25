import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = Path(os.getenv("QMJ_WORK", HERE.parent / "qmj_run")).resolve()
CACHE = WORK / "cache"
OUT = WORK / "results"
START, END = "20170103", "20261223"
MARKET = ["post_close", "amount", "rq_is_suspended"]
PROF = "feat_fopr_24 feat_fopr_34 feat_fopr_36 feat_fopr_40 feat_fcfl_16".split()
GROW = "feat_fgro_54 feat_fimp_13 feat_fgro_56 feat_fgro_55 feat_fyoy_15".split()
FIVE = "feat_fgro_07 feat_fgro_19 feat_fgro_33 feat_fgro_35".split()
SAFE = "feat_fbal_14 feat_fbal_44 feat_fcfl_14 feat_fopr_88".split()
CAP, FLOAT, BP, EP, DIV = "feat_fval_29 feat_fval_31 feat_fval_18 feat_fval_04 feat_fval_20".split()
FIN = PROF + GROW + FIVE + SAFE + [CAP, FLOAT, BP, EP, DIV]


def connect():
    import quantzone as qz
    from dotenv import load_dotenv

    load_dotenv(Path(os.getenv("QMJ_ENV", HERE / ".env")))
    url = os.environ.get("QUANT_BASE_URL", "https://api.quantzonetech.com").rstrip("/")
    if url != "https://api.quantzonetech.com":
        raise ValueError("请使用 QuantZone 正式站")
    qz.init(os.environ["QUANT_ACCESS_KEY"], os.environ["QUANT_SIGN_SECRET"], base_url=url)
    return qz


def rank_z(values):
    ranks = values.rank()
    return (ranks - ranks.mean()) / ranks.std(ddof=0)


def score(frame):
    frame = frame.copy()
    frame[["feat_fbal_14", "BAB", "EVOL"]] *= -1
    def pillar(names):
        parts = frame[names].apply(rank_z)
        return rank_z(parts.mean(axis=1).where(parts.count(axis=1) >= 2))

    result = pd.DataFrame(index=frame.index)
    p = result["Prof"] = pillar(PROF)
    g = result["Grow"] = pillar(GROW)
    s = result["Safe"] = pillar(SAFE + ["BAB", "EVOL"])
    g5 = result["Grow5"] = pillar(FIVE)
    q = result["QMJ_Only"] = rank_z(p + g + s)
    q5 = result["QMJ_5Y"] = rank_z(p + g5 + s)
    v = result["Value_Only"] = rank_z(rank_z(frame[BP]) + rank_z(frame[EP]))
    d = result["Dividend_Only"] = rank_z(frame[DIV])
    result["QARP_Val"] = rank_z(q + v)
    result["QARP_Div"] = rank_z(q + d)
    result["QARP_Val_5Y"] = rank_z(q5 + v)
    result["QMJ_Payout"] = rank_z(p + g + s + d)
    return result


def eligible(snapshot, close, amount, normal, age):
    base = close.gt(0)
    trading = base & normal.eq(1)
    seasoned = trading & age.ge(180)
    cap = snapshot[CAP].reindex(close.index)
    valid = seasoned & cap.gt(0) & amount.notna()
    large = cap.gt(cap[valid].quantile(.30))
    liquid = amount.gt(amount[valid].quantile(.20))
    pool = valid & large & liquid
    counts = dict(priced=base.sum(), trading=trading.sum(), seasoned=seasoned.sum(),
                  eligible=valid.sum(), pool=pool.sum(), suspended_share=1-trading.sum()/base.sum(),
                  new_share=1-seasoned.sum()/trading.sum(), micro_share=1-large[valid].mean(),
                  illiquid_share=1-liquid[valid].mean(), combined_share=1-pool.sum()/valid.sum())
    return snapshot.reindex(pool[pool].index), counts


def select(values, n, group):
    # 分数并列时按六位代码排序，分组人数相差至多一人。
    ordered = values.dropna().sort_index().sort_values(kind="stable")
    return ordered.index[len(ordered)*group//n:len(ordered)*(group+1)//n]


def targets(scores, snapshot):
    portfolios = {}

    def add(name, ids, weighted=False):
        w = snapshot.loc[ids, FLOAT] if weighted else pd.Series(1., index=ids)
        w = w[w > 0]
        if w.empty:
            raise ValueError(f"{name} 无有效权重")
        portfolios[name] = w / w.sum()

    q = scores.QMJ_Only
    for i in range(5):
        ids = select(q, 5, i)
        add(f"Q{i+1}", ids)
        add(f"Q{i+1}_VW", ids, True)
    for key in ("Prof", "Grow", "Safe"):
        for tag, i in (("Low", 0), ("High", 4)):
            add(key + "_" + tag, select(scores[key], 5, i))
    small = snapshot[CAP] <= snapshot[CAP].median()
    for label, size in (("Small", small), ("Big", ~small)):
        for grade, quality in (("Q", q >= q.quantile(.7)), ("J", q <= q.quantile(.3))):
            add(label + "_" + grade, q.index[size & quality], True)
    for key in ("Value_Only", "Dividend_Only", "QMJ_Only", "QARP_Val", "QARP_Div",
                "QMJ_5Y", "QARP_Val_5Y", "QMJ_Payout"):
        ids = select(scores[key], 10, 9)
        add(key, ids)
        if key not in ("QMJ_5Y", "QARP_Val_5Y", "QMJ_Payout"):
            add(key + "_VW", ids, True)
    add("Universe", snapshot.index)
    return pd.DataFrame(portfolios).fillna(0.)


def demo():
    data = pd.read_csv(HERE / "demo_data" / "monthly.csv.gz", dtype={"date": str})
    records = []
    for day, sample in data.groupby("date"):
        sample = sample.set_index("code")
        scores = score(sample)
        for name in ("Value_Only", "Dividend_Only", "QMJ_Only", "QARP_Val", "QARP_Div"):
            ids = select(scores[name], 10, 9)
            if day == data.date.min():
                print(day, name, list(ids))
            if day != data.date.max():
                records.append((day, name, sample.loc[ids, "next_return"].fillna(0).mean()))
    returns = pd.DataFrame(records, columns=["signal", "portfolio", "return"])
    nav = (1 + returns.pivot(index="signal", columns="portfolio", values="return")).cumprod()
    print("信号月末对应的下一月末净值", nav.round(4), sep="\n")
