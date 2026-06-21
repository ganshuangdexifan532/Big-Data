# 基于 Enron 邮件数据的企业内部风险与异常行为分析

这是一个可一键运行的 Python 数据分析项目，用于完成《大数据分析与安全》期末大作业中“基于 Enron 邮件数据的企业内部风险与异常行为分析”的完整流程。

项目会自动完成：

- CSV / XLSX / maildir / TAR / ZIP 数据读取
- 邮件字段清洗与去重
- 多收件人拆分为通信边
- 基础统计分析
- 用户行为画像特征构建
- NetworkX 通信网络分析
- 统计规则与 Isolation Forest 异常检测
- 高频词、风险关键词、TF-IDF 文本分析
- PNG 可视化图表生成
- 独立的 Markdown 分析报告生成脚本

## 项目结构

```text
enron_risk_analysis/
│
├── data/
│   └── 放原始数据
│
├── outputs/
│   ├── figures/
│   ├── clean_emails.csv
│   ├── email_edges.csv
│   ├── user_features.csv
│   ├── network_metrics.csv
│   ├── risk_users.csv
│   ├── top_keywords.csv
│   ├── risk_keywords_stats.csv
│   └── analysis_report.md
│
├── main.py
├── generate_report.py
├── requirements.txt
└── README.md
```

## 安装依赖

建议在虚拟环境中运行：

```bash
pip install -r requirements.txt
```

## 运行方式

通用命令：

```bash
python main.py --input_path ./data/你的数据文件或邮件文件夹或归档路径 --output_dir ./outputs
```

如果使用当前工作区里已有的 Enron ZIP 数据，可以在本项目目录下运行：

```bash
python main.py --input_path ../可用数据/enron_mail_20150507.zip --output_dir ./outputs --timezone America/Chicago
```

如果你的数据已经放入本项目的 `data/` 目录，例如 `data/enron_emails.csv`：

```bash
python main.py --input_path ./data/enron_emails.csv --output_dir ./outputs
```

如果你的数据是 maildir 文件夹：

```bash
python main.py --input_path ./data/maildir --output_dir ./outputs --timezone America/Chicago
```

数据分析完成后，使用独立脚本生成 Markdown 报告：

```bash
python generate_report.py --output_dir ./outputs
```

如需指定报告文件位置：

```bash
python generate_report.py --output_dir ./outputs --report_path ./outputs/analysis_report.md
```

## 字段自动适配逻辑

程序会将不同表格字段名自动映射为统一字段：

- `from`：支持 `from`、`sender`、`sender_email`、`from_email` 等
- `to`：支持 `to`、`recipient`、`recipients`、`receiver` 等
- `cc` / `bcc`：支持常见抄送、密送字段
- `date`：支持 `date`、`sent_date`、`timestamp`、`datetime` 等
- `subject`：支持 `subject`、`title` 等
- `body`：支持 `body`、`content`、`message_body`、`text` 等
- `folder`：支持 `folder`、`mail_folder`、`file`、`path` 等
- `message_id`：支持 `message_id`、`message-id`、`id` 等

如果表格包含 Kaggle Enron 常见的原始 `message` 字段，程序会自动解析邮件头，提取 `From`、`To`、`Cc`、`Bcc`、`Date`、`Subject`、`Body`、`Message-ID` 等字段。

如果 ZIP 中包含 TAR 邮件归档，程序会自动进入 TAR 包并流式解析邮件，不需要手动解压出大文件。

## 主要参数

```bash
python main.py --help
```

常用参数：

- `--input_path`：输入数据路径，必填，支持 CSV、XLSX、maildir、TAR、ZIP
- `--output_dir`：输出目录，默认 `./outputs`
- `--timezone`：工作时间分析使用的时区，默认 `UTC`
- `--min_date`：有效邮件日期下限，默认 `1998-01-01`
- `--max_date`：有效邮件日期上限，默认 `2004-12-31`
- `--contamination`：Isolation Forest 异常比例，默认 `0.03`
- `--centrality_limit`：betweenness/closeness 中心性计算的最大节点数，默认 `2500`
- `--network_plot_nodes`：网络图展示的活跃用户数量，默认 `100`
- `--max_tfidf_docs`：TF-IDF 最多使用的非空邮件文本数，默认 `200000`
- `--max_emails`：可选，仅解析前 N 封原始邮件，适合快速测试
- `--run_kmeans`：可选，启用 KMeans 文本聚类并输出 `email_topics.csv`

## 输出文件说明

- `outputs/clean_emails.csv`：清洗后的结构化邮件数据
- `outputs/email_edges.csv`：拆分后的邮件通信边
- `outputs/user_features.csv`：用户行为画像特征表
- `outputs/network_metrics.csv`：通信网络指标
- `outputs/risk_users.csv`：统计规则与 Isolation Forest 异常用户结果
- `outputs/top_keywords.csv`：高频词与 TF-IDF 关键词
- `outputs/risk_keywords_stats.csv`：风险关键词统计
- `outputs/figures/*.png`：所有可视化图表
- `outputs/analysis_report.md`：由 `generate_report.py` 根据现有分析结果生成的 Markdown 报告
- `outputs/run_metadata.json`：运行过程元数据

## 结果解释注意事项

本项目输出的是数据层面的异常线索，不能直接判定任何用户存在违规行为或内部威胁。报告中使用“值得进一步关注”“存在异常线索”等表述，避免把模型结果解释为事实结论。

由于没有真实标签，Isolation Forest 属于无监督异常检测，不能使用准确率、召回率、F1 等监督学习指标评价模型效果。后续如果获得人工复核标签，才可以进一步做监督学习建模和模型评估。
