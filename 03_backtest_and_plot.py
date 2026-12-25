import argparse
import json

import numpy as np
import pandas as pd

from qmj import CACHE, END, OUT, START, connect, demo


def backtest():
    qz = connect()
    bt = qz.load_backtest_data()
    price = bt.data["close_price"].loc[START:END]
    days = price.index
    monthly = pd.read_parquet(CACHE / "weights.parquet")
    missing = monthly.index.get_level_values("ukey").difference(price.columns)
    if len(missing):
        raise ValueError(f"撮合数据缺少股票 {missing.tolist()}")
    periods = pd.to_datetime(days).to_period("M")
    result = pd.DataFrame(index=days[1:])
    turnover = {}
    for key in [*monthly, "QARP_Val_free"]:
        free = key == "QARP_Val_free"
        targets = monthly["QARP_Val" if free else key].unstack(fill_value=0.)
        if not np.allclose(targets.sum(axis=1), 1) or (targets < 0).any().any():
            raise ValueError(key)
        targets = targets.loc[:, targets.gt(0).any()]
        if targets.index[0] != "20161230" or not (pd.to_datetime(targets.index).to_period("M") + 1).equals(periods.unique()):
            raise ValueError("信号月份不连续")
        targets.index = periods.unique()
        w = targets.reindex(periods).set_axis(days)
        res = qz.backtest_strategy(w, bt, START, END, output_dir=OUT, plot_filename=key,
                                   benchmark="000300", total_money=1e8, plot=None,
                                   sizing_mode="current_equity", fee=0 if free else .0001,
                                   rule_fee=0 if free else .0005)
        dr = res.daily_return
        if not days[1:].equals(dr.index) or not np.isfinite(dr).all():
            raise ValueError(f"{key} 收益日期或数值异常")
        result[key] = dr
        turn = float(res.stats["turnover"])
        bilateral = float(targets.diff().abs().sum().sum() / len(dr))
        turnover[key] = dict(sdk_turnover=turn, target_turnover=bilateral)
        print(key, "终值", round((1 + dr).prod(), 5), "换手", turn, bilateral, flush=True)
    result.to_csv(OUT / "sdk_daily.csv", index_label="date")
    (OUT / "turnover.json").write_text(json.dumps(turnover, allow_nan=False, indent=2))


def spread(r):
    return (r.Small_Q + r.Big_Q - r.Small_J - r.Big_J) / 2


def stats(r, nav):
    years = (pd.Timestamp(END) - pd.Timestamp(START)).days / 365.25
    return dict(total=nav.iloc[-1]-1, cagr=nav.iloc[-1]**(1/years)-1,
                mdd=(nav/nav.cummax()-1).min(), volatility=r.std()*np.sqrt(252),
                sharpe=r.mean()/r.std()*np.sqrt(252))


def table(frame, digits=4):
    def fmt(x):
        return f"{x:.{digits}f}" if isinstance(x, (float, int)) else str(x)
    rows = [["项目", *map(str, frame.columns)], ["---"] + ["---:"] * len(frame.columns)]
    rows += [[str(i)] + [fmt(x) for x in row] for i, row in frame.iterrows()]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def report():
    from scipy.stats import spearmanr, ttest_1samp
    from figures import charts

    r = pd.read_csv(OUT / "sdk_daily.csv", index_col=0, float_precision="round_trip")
    r.index = r.index.astype(str)
    indices = pd.read_parquet(CACHE / "index.parquet").loc[START:END]
    if not indices.index.equals(r.index.insert(0, START)) or indices.isna().any().any():
        raise ValueError("指数价格与撮合日历不一致，请补齐后用 --report-only 生成报告")
    r = r.join(indices.pct_change(fill_method=None).iloc[1:])
    turn = json.loads((OUT / "turnover.json").read_text())
    monthly = (1 + r).groupby(r.index.str[:6]).prod() - 1
    monthly["QMJ_FF"] = spread(monthly)
    r["QMJ_FF"] = spread(r)
    nav = (1 + r).cumprod()
    nav.loc[START] = 1.
    nav = nav.sort_index()
    annual = (1 + r).groupby(r.index.str[:4]).prod() - 1
    metrics = {}
    relative = []
    for key in r:
        info = stats(r[key], nav[key])
        info.update(turn.get(key, {}))
        for ref in ("000300.XSHG", "000906.XSHG", "000985.XSHG", "Universe"):
            if key == ref:
                continue
            excess = stats(r[key]-r[ref], nav[key]/nav[ref])
            row = {"excess_"+k: excess[k] for k in ("cagr", "mdd", "sharpe")}
            relative.append(dict(strategy=key, benchmark=ref, **row))
            if ref == "000300.XSHG":
                info.update(row)
        metrics[key] = info
    test = {freq: dict(n=len(values), mean=values.mean(), t=ttest_1samp(values, 0).statistic)
            for freq, values in (("daily", r.QMJ_FF), ("monthly", monthly.QMJ_FF))}
    mono = {}
    for kind in ("", "_VW"):
        names = [f"Q{i}{kind}" for i in range(1, 6)]
        rates = [metrics[k]["cagr"] for k in names]
        mono[kind or "EW"] = dict(spearman=spearmanr(range(5), rates).statistic,
                                  increasing_pairs=int((np.diff(rates) > 0).sum()),
                                  q5_minus_q1=rates[-1]-rates[0],
                                  winning_years=int((annual[names[-1]] > annual[names[0]]).sum()))
    cost = {k: metrics["QARP_Val_free"][k]-metrics["QARP_Val"][k] for k in ("total", "cagr")}
    audit = {k: pd.read_csv(OUT / f"{k}_annual.csv", index_col=0) for k in ("pool", "coverage")}
    records = [json.loads(line) for line in (CACHE / "quota.jsonl").read_text().splitlines()]
    before, after = records[0]["before"], records[-1]["after"]
    used = 0
    prev = before
    for row in records:
        if row["before"]["time"][:10] == prev["time"][:10]:
            used += prev["available_bytes"] - row["before"]["available_bytes"]
        used += row["used"]
        prev = row["after"]
    summary = dict(start=START, end=END, first_return=r.index[0], days=len(r),
                   nav_file="nav.csv", daily_file="daily_returns.csv", monthly_file="monthly.csv",
                   metrics=metrics, annual=annual.to_dict(), factor_test=test, monotonicity=mono,
                   fee_drag=cost, quota=dict(before=before, after=after, used=used),
                   relative=relative, **{k: v.to_dict() for k, v in audit.items()})
    for name, df in (("daily_returns", r), ("nav", nav), ("annual", annual), ("monthly", monthly)):
        if not np.isfinite(df).all().all():
            raise ValueError(name)
        df.to_csv(OUT / (name+".csv"), index_label="date")
    pd.DataFrame(relative).to_csv(OUT / "relative.csv", index=False)
    detail = pd.DataFrame(metrics).T.fillna("—")
    detail.to_csv(OUT / "metrics.csv", index_label="strategy")
    (OUT / "qmj_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    images = charts(nav, annual, metrics)
    body = f"""# A 股质量与估值组合实测

2017-01-03 净值为 1，2017-01-04 首次建仓，至 2026-12-23 有 {len(r)} 个日收益。末年不含截止日后的交易。初始资金一亿元。SDK 可用配额从 {before['available_bytes']:,} 到 {after['available_bytes']:,} 字节，按配额记录逐日统计消耗 {used:,} 字节，复用本地撮合包。

每月月末更新目标权重、月内目标权重不变，由 QuantZone SDK 引擎按 `current_equity` 口径逐日维持目标权重并扣减双边万一佣金、卖出万五印花税与红利税；SDK `stats['turnover']` 反映目标权重变动口径的换手率。

上月末 PIT 信号自本月首个交易日作为目标输入，T+1 执行。撮合包没有独立的逐日 ST 标记，不以当前名称回溯过滤。指数取收盘价。无费组保留红利税，QARP_Val 相对无费组的累计收益拖累为 {cost['total']*100:.4f} 个百分点，CAGR 拖累为 {cost['cagr']*100:.4f} 个百分点，包含换仓和月内微调及其复利影响。

## 收益与风险

等权质量五组从低到高，Q5 与 Q1 年化差为 {mono['EW']['q5_minus_q1']*100:.2f} 个百分点，十个年份中有 {mono['EW']['winning_years']} 年 Q5 跑赢 Q1。流通市值加权后，Q4 年化 {metrics['Q4_VW']['cagr']:.2%}，Q5 年化 {metrics['Q5_VW']['cagr']:.2%}。

等权前 10% 中，质量加估值相对纯估值的年化差为 {(metrics['QARP_Val']['cagr']-metrics['Value_Only']['cagr'])*100:+.2f} 个百分点，质量加股息相对纯股息的年化差为 {(metrics['QARP_Div']['cagr']-metrics['Dividend_Only']['cagr'])*100:+.2f} 个百分点。严格五年成长窗口下，质量覆盖率从 {audit['coverage'].QMJ_Only.mean():.2%} 变为 {audit['coverage'].QMJ_5Y.mean():.2%}，选股范围随之变化。

[每日净值](nav.csv) · [每日收益](daily_returns.csv) · [月收益](monthly.csv) · [年度收益](annual.csv) · [各基准超额](relative.csv) · [月度覆盖率](coverage_monthly.csv)

收益率、回撤、换手均用小数。波动和零利率夏普按 252 日折算。CAGR 按自然日计算，最大回撤含初始净值。超额年化与回撤按相对净值计算，超额夏普按日收益差计算。表内基准为沪深 300，其他比较见 relative.csv。target_turnover 为目标权重绝对变化之和除以收益天数，未含初次建仓。— 表示不适用。后缀 VW 为流通市值加权，四个规模质量组合也采用流通市值。

{table(detail, 6)}

Q1 至 Q5 依质量从低到高排序。Prof、Grow、Safe 为盈利、成长、安全，Low 和 High 指最低和最高的 20%。Big、Small 为大盘和小盘，Q、J 为高质量和低质量。Only 为单信号，QARP_Val 和 QARP_Div 为质量叠加估值和股息，5Y 只替换成长支柱，Payout 为股息率代理派息的四支柱组合。Universe 为股票池等权。sdk_turnover 为单边目标换手，本次双边值与其两倍的最大绝对差为 {max(abs(v['target_turnover']-2*v['sdk_turnover']) for v in turn.values()):.2e}。

## 分年度复利收益

{table(annual.T, 5)}

## 五组单调性

依次为组序与 CAGR 的秩相关、相邻递增对数（共 4 对）、Q5 减 Q1 年化差、Q5 胜出年数。

{table(pd.DataFrame(mono).T)}

## 规模与质量

QMJ_FF 为两组优质组合等权平均减两组低质量组合等权平均。按日和按月分别计算四条腿的收益差，月度先对每条腿复利。年度表使用日差复利。t 值为均值相对零的单样本检验，未调整自相关。理论多空未计融券与融资成本。

{table(pd.DataFrame(test).T, 7)}

## 股票池与覆盖率

按目标生效年份汇总月末截面。停牌、上市不足 180 日依次以上一步为分母，市值与成交额分别在两项数据有效的同一截面计算。combined_share 为两项合计剔除比例。覆盖率为筛选后各月非空比例的算术均值。

{table(audit['pool'])}

{table(audit['coverage'].T)}

## 图表

"""
    body += "\n\n".join(f"![{p.stem}](figures/{p.name})" for p in images)
    (OUT / "qmj_report_tables.md").write_text(body+"\n", encoding="utf-8")
    print(detail.to_string(), test, mono, cost, used, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        if not args.report_only:
            backtest()
        report()
