# CLI 与配置

## 安装与工作目录

PaperScout 工具来自 `https://github.com/hyuqing730/paper_read_agent`。
使用包含 `pyproject.toml`、`src/paper_scout` 的新版项目；旧版只有 Streamlit 入口，不能满足本 skill。
若工具未安装，先定位用户已有的项目，按项目 README 在虚拟环境安装；不臆造本机路径。

```bash
python -m pip install -e .          # 在应用仓库执行：基础 CLI、BM25、抓取、LLM
python -m pip install -e '.[semantic]'  # 可选：本地语义模型和向量库
python -m paper_scout doctor
```

安装后可从任意研究目录调用。默认读当前目录的 `.env`，默认数据目录是当前目录的 `data/`。
环境变量 `PAPERSCOUT_ENV_FILE`、`PAPERSCOUT_DATA_DIR`、`PAPERSCOUT_DB_PATH`、`PAPERSCOUT_VECTOR_DIR` 可以显式设置位置。
运行及续跑必须使用同一个数据库。密钥仅放环境变量或 `.env`，不写入 YAML、skill 或聊天。
`doctor` 只检查本地依赖和非空配置，不证明 API 凭据有效，也不发网络请求。

## 研究配置

```yaml
project_name: graph-anomaly
research_goal: 找出利用自监督学习进行图异常检测的方法
conferences: [ICLR, NeurIPS]
years: [2024, 2025]
include_criteria: 自监督学习；图异常检测
exclude_criteria: 只做图分类且没有异常检测任务
required_keywords: graph, anomaly
optional_keywords: self-supervised, contrastive
negative_keywords: ""
synonyms: outlier detection
abbreviations: ""
method_taxonomy: "自监督: self-supervised, contrastive learning"
include_no_abstract: true
top_k: 500
prefilter_limit: 500
screening_prompt: 证据不足时保留为可能相关
prompt_version: v1
retrieval: hybrid
```

支持会议：AAAI、WWW、KDD、ICLR、NeurIPS、ICML、SIGIR。
配置不包含 API 密钥、模型端点或模型名字；这些由运行环境提供并写入运行记录。
`retrieval: lexical` 仅使用 BM25 与关键词，适用于用户明确选择无需语义模型的场景。
`prefilter_limit` 是候选软上限；强匹配和缺摘要记录会被保留，所以候选数可能超过该值。
`include_no_abstract: false` 不删除缺摘要记录，它们单独标记且不进入 LLM 调用。

## 命令

```bash
paper-scout run --config research.yaml --max-new-calls 0
paper-scout run --config research.yaml --refresh-sources --enrich-limit 100 --max-new-calls 100
paper-scout status --run-id <返回的ID>
paper-scout resume --run-id <返回的ID> --max-new-calls 100
paper-scout export --run-id <返回的ID> --output ./exports
```

`run --output ./results` 在指定目录下建立独立的 run_id 子目录。
`export` 复制该运行已经保存的文件快照；不会把当前数据库内容冒充为旧运行输出。
stdout 是 JSON，诊断文本走 stderr。退出码 1 表示失败；预算用尽的 `awaiting_screening` 返回 0，不代表全量筛选已完成。
新增调用上限按论文筛选尝试计数，缓存和缺摘要不占用；SDK 网络重试可能产生额外 HTTP 请求，因此它不是精确金额预算。

## 状态与恢复

- `awaiting_screening`：仍有论文因本轮限额未筛选，可以 resume。
- `screening_failed`：存在模型/格式/证据校验失败；修复配置或临时故障后可 resume，成功缓存会跳过。
- `needs_metadata`：保留缺摘要论文。补全后创建新 run，避免覆盖旧语料快照的含义。
- `failed`：查看 JSON error 与 run_id。源站故障、缺少依赖或语料变化均需先解决。
- `completed`：本轮可筛选候选处理完毕；不表示人工审查或全文阅读完成。

run.json 保存配置、版本、各阶段数量、语料哈希、最后一轮筛选统计及输出路径。
resume 检查语料和模型身份；有变化时要求新建运行。
