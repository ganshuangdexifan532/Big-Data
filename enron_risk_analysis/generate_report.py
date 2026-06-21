#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the Markdown analysis report from existing pipeline outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 10) -> str:
    if df.empty:
        return "暂无可用数据。"
    view = df.loc[:, [column for column in columns if column in df.columns]].head(max_rows).copy()
    if view.empty:
        return "暂无可用数据。"

    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if abs(value) >= 1000:
                return f"{value:,.0f}"
            return f"{value:.4f}".rstrip("0").rstrip(".")
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        return str(value).replace("\n", " ").replace("|", "/")[:120]

    headers = list(view.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(fmt(row[column]) for column in headers) + " |")
    return "\n".join(lines)


def load_csv(output_dir: Path, name: str) -> pd.DataFrame:
    path = output_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Required analysis output is missing: {path}")
    return pd.read_csv(path, low_memory=False)


def build_stats(user_features: pd.DataFrame, network_metrics: pd.DataFrame, metadata: dict) -> dict:
    cleaning_meta = metadata.get("cleaning", {})
    total_emails = int(cleaning_meta.get("clean_rows", 0) or 0)
    total_users = int(len(user_features))

    if "weighted_degree" in network_metrics.columns:
        # Every directed email edge contributes once to its sender and once to
        # its recipient in weighted degree.
        total_edges = int(round(pd.to_numeric(network_metrics["weighted_degree"], errors="coerce").fillna(0).sum() / 2))
    else:
        total_edges = 0

    top_sent = (
        user_features[["user", "sent_count"]]
        .sort_values("sent_count", ascending=False)
        .rename(columns={"user": "from"})
        .head(20)
    )
    top_received = (
        user_features[["user", "received_count"]]
        .sort_values("received_count", ascending=False)
        .rename(columns={"user": "recipient"})
        .head(20)
    )
    return {
        "total_emails": total_emails,
        "total_users": total_users,
        "total_edges": total_edges,
        "top_sent": top_sent,
        "top_received": top_received,
    }


def render_report(
    metadata: dict,
    stats: dict,
    network_metrics: pd.DataFrame,
    risk_users: pd.DataFrame,
    top_keywords: pd.DataFrame,
    risk_keyword_stats: pd.DataFrame,
) -> str:
    input_metadata = metadata.get("input", {})
    clean_metadata = metadata.get("cleaning", {})
    network_meta = metadata.get("network", {})
    text_meta = metadata.get("text", {})

    total_emails = stats["total_emails"]
    total_users = stats["total_users"]
    total_edges = stats["total_edges"]
    source_type = input_metadata.get("source_type", "unknown")
    input_path = input_metadata.get("input_path", "")
    source_type_display = str(source_type)
    if clean_metadata.get("resume_from_outputs"):
        source_type_display = (
            f"{source_type}（本次从已有 clean_emails.csv 和 email_edges.csv 恢复生成后续输出；原始输入路径仍见上方）"
        )

    top_risk = risk_users.head(20).copy()
    top_core = network_metrics.sort_values(["pagerank", "weighted_degree"], ascending=False).head(10)
    top_bridge = network_metrics.sort_values("betweenness_centrality", ascending=False).head(10)

    if not top_risk.empty and "risk_score" in top_risk.columns:
        top_risk_min = float(top_risk["risk_score"].min())
        top_risk_max = float(top_risk["risk_score"].max())
        anomaly_score_note = (
            f"图中横轴采用不从 0 开始的局部缩放，因为 Top 20 综合异常分数集中在 "
            f"{top_risk_min:.3f}～{top_risk_max:.3f}。柱形末端标出三位小数；该缩放仅用于增强细微差异的可读性，"
            "不表示用户之间存在很大的绝对风险差距。"
        )
    else:
        anomaly_score_note = "暂无足够数据解释异常分数图。"

    watched_users_text = []
    for _, row in top_risk.head(5).iterrows():
        reason = row.get("stat_rule_reasons", "")
        if not reason:
            reason = "Isolation Forest 综合特征分数较高"
        watched_users_text.append(f"- `{row['user']}`：{reason}；综合异常分数 {row.get('risk_score', 0):.3f}。")
    if not watched_users_text:
        watched_users_text.append("- 暂无足够数据生成用户级异常排序。")

    if text_meta.get("keyword_sampled") or text_meta.get("tfidf_sampled"):
        sampled_docs = text_meta.get("keyword_docs", text_meta.get("tfidf_docs", 0)) or 0
        tfidf_note = f"为控制内存使用，高频词与 TF-IDF 对 {sampled_docs:,} 封非空文本邮件进行固定随机抽样；风险关键词统计仍按清洗数据逐条匹配。"
    else:
        tfidf_docs = text_meta.get("tfidf_docs", 0) or 0
        tfidf_note = f"高频词与 TF-IDF 使用 {tfidf_docs:,} 封非空文本邮件。"

    centrality_note = (
        "网络中心性在完整网络上计算。"
        if network_meta.get("centrality_scope") == "full_graph"
        else f"为避免大规模图计算过慢，betweenness/closeness 在 weighted_degree 最高的 {network_meta.get('centrality_limit')} 个节点子图上计算，其余节点记为 0。"
    )
    if clean_metadata.get("resume_from_outputs"):
        cleaning_stats_block = f"""- 本次为恢复运行，后续产物从已有 `clean_emails.csv` 和 `email_edges.csv` 继续生成，未重新解析原始 ZIP/TAR。
- 当前清洗后记录数：{clean_metadata.get('clean_rows', 0):,}
- 详细删除分项以首次完整解析时的日志和中间结果为准；恢复运行不会重复计算这些删除分项。"""
    else:
        cleaning_stats_block = f"""- 原始记录数：{clean_metadata.get('raw_rows', 0):,}
- 缺失发件人删除：{clean_metadata.get('missing_sender_rows_removed', 0):,}
- 无效日期删除：{clean_metadata.get('invalid_date_rows', 0):,}
- 异常日期范围删除：{clean_metadata.get('out_of_range_date_rows', 0):,}
- 重复邮件删除：{clean_metadata.get('duplicate_rows_removed', 0):,}"""

    return f"""# 基于 Enron 邮件数据的企业内部风险与异常行为分析

## 摘要

本项目围绕 Enron 邮件通信数据构建了一套企业内部风险与异常行为分析流程，覆盖数据清洗、通信边构建、用户行为画像、通信网络分析、文本关键词分析和异常检测。清洗后共得到 **{total_emails:,}** 封邮件、**{total_users:,}** 个用户节点和 **{total_edges:,}** 条通信边。

需要强调的是，本报告中的“异常用户”或“风险线索”仅表示数据层面值得进一步关注的现象，例如邮件量显著偏高、非工作时间活跃、网络中心性较高或风险关键词较多。它不代表真实违规、欺诈或内部威胁结论。

## 数据说明

- 输入路径：`{input_path}`
- 自动识别的数据类型：`{source_type_display}`
- 清洗后邮件数：{total_emails:,}
- 用户数：{total_users:,}
- 通信边数：{total_edges:,}

## 数据清洗过程

1. 统一字段名并补齐缺失字段。
2. 从发件人、收件人、抄送和密送字段中提取邮箱地址。
3. 解析日期并过滤无法解析或超出设定范围的日期。
4. 删除缺失发件人的记录并进行邮件去重。
5. 将一封邮件的多个收件人拆分为多条通信边。

清洗统计：

{cleaning_stats_block}

## 方法设计

- 基础统计：统计发件、收件、月度趋势、工作日/周末和工作时间/非工作时间邮件量。
- 用户画像：构建邮件量、联系人数量、活跃天数、非工作时间比例、文本长度和风险关键词等特征。
- 网络分析：使用 NetworkX 构建有向加权邮件网络。{centrality_note}
- 异常检测：结合统计规则与 Isolation Forest。
- 文本分析：统计高频词、风险关键词频率和 TF-IDF 重要词。{tfidf_note}

## 基础统计分析结果

![每月邮件数量趋势](figures/monthly_email_trend.png)

![发件数量 Top 20 用户](figures/top20_senders.png)

![收件数量 Top 20 用户](figures/top20_recipients.png)

![工作时间与非工作时间邮件数量对比](figures/worktime_vs_offhour.png)

![周末与工作日邮件数量对比](figures/weekday_vs_weekend.png)

发件数量 Top 10：

{markdown_table(stats['top_sent'], ['from', 'sent_count'], max_rows=10)}

收件数量 Top 10：

{markdown_table(stats['top_received'], ['recipient', 'received_count'], max_rows=10)}

## 通信网络分析结果

![通信网络图](figures/communication_network_top100.png)

该图以 weighted degree 较高的活跃用户为候选范围，将双向通信合并，并仅展示筛选后的最强内部连接；具体展示的节点数和边数见图内副标题。节点大小表示通信总强度，连线粗细表示通信频率，颜色表示网络结构上联系较紧密的通信群体。图中省略了较弱关系，因此不代表候选用户之间的全部通信。

核心用户 Top 10：

{markdown_table(top_core, ['user', 'weighted_degree', 'degree', 'pagerank'], max_rows=10)}

桥接用户 Top 10：

{markdown_table(top_bridge, ['user', 'betweenness_centrality', 'weighted_degree', 'degree'], max_rows=10)}

## 文本分析结果

![风险关键词词频图](figures/risk_keyword_frequency.png)

风险关键词统计 Top 10：

{markdown_table(risk_keyword_stats, ['keyword', 'occurrence_count', 'email_count', 'user_count'], max_rows=10)}

高频词与 TF-IDF 关键词 Top 20：

{markdown_table(top_keywords, ['keyword', 'count', 'tfidf_score'], max_rows=20)}

## 异常用户识别结果

![用户异常分数 Top 20](figures/top20_anomaly_scores.png)

{anomaly_score_note}

![用户特征相关性热力图](figures/user_feature_correlation_heatmap.png)

异常用户 Top 20：

{markdown_table(top_risk, ['user', 'risk_score', 'anomaly_score', 'is_anomaly', 'stat_rule_count', 'stat_rule_reasons'], max_rows=20)}

## 风险线索解释

以下用户在本次数据分析中值得进一步关注，但这不是违规判断：

{chr(10).join(watched_users_text)}

## 局限性

1. 数据集没有真实内部威胁标签，不能使用监督学习指标评价模型效果。
2. 风险关键词采用简单匹配，可能存在误报和漏报。
3. 网络中心性是结构性指标，不代表动机或行为性质。
4. Isolation Forest 只能识别相对少见的行为模式，不能证明异常原因。

## 总结与建议

本项目形成了一套可复现的邮件风险线索挖掘流程。正式研判时应遵循“数据线索 + 业务背景 + 人工复核”的原则，避免仅凭模型分数得出结论。
"""


def generate_report(output_dir: Path, report_path: Path | None = None) -> Path:
    output_dir = output_dir.expanduser().resolve()
    metadata_path = output_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Required metadata file is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    user_features = load_csv(output_dir, "user_features.csv")
    network_metrics = load_csv(output_dir, "network_metrics.csv")
    risk_users = load_csv(output_dir, "risk_users.csv")
    top_keywords = load_csv(output_dir, "top_keywords.csv")
    risk_keyword_stats = load_csv(output_dir, "risk_keywords_stats.csv")
    stats = build_stats(user_features, network_metrics, metadata)
    report = render_report(metadata, stats, network_metrics, risk_users, top_keywords, risk_keyword_stats)

    destination = report_path.expanduser().resolve() if report_path else output_dir / "analysis_report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return destination


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the Enron Markdown report from existing analysis outputs.")
    parser.add_argument("--output_dir", default="./outputs", help="Directory containing analysis CSV files and run_metadata.json.")
    parser.add_argument("--report_path", default=None, help="Optional destination path. Default: <output_dir>/analysis_report.md")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    report_path = Path(args.report_path) if args.report_path else None
    destination = generate_report(Path(args.output_dir), report_path)
    print(f"Report written to {destination}")


if __name__ == "__main__":
    main()
