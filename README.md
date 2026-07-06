# PaperScout V2 分阶段证据筛选 Agent

PaperScout 是一个论文采集与标题摘要筛选系统。面向 2024–2026 年的 AAAI、WWW、KDD、ICLR、NeurIPS、ICML、SIGIR **主会正式录用研究论文**。

## 工作流

```text
获取主会 accepted list
→ 保存基础元数据
→ 分批补全摘要和 DOI
→ 构建本地语义向量索引（sentence-transformers + ChromaDB）
→ 用户创建筛选项目和筛选标准版本
→ 向量 Top-K 高召回粗检索 + BM25 + 关键词合并
→ 仅对候选集调用 API 做标题摘要细筛
→ 生成标题摘要最终候选
→ 可选人工确认
→ 导出分阶段 CSV（4 张表 + ZIP）
```

## 环境安装

打开 Anaconda Prompt：

```bat
cd 你的路径\PaperScout_evidence_agent

conda create -n paper_scout python=3.11 -y
conda activate paper_scout

pip install -r requirements.txt
copy .env.example .env
```

编辑 `.env`，配置  API：

```env
LLM_PROVIDER=
LLM_BASE_URL=
LLM_API_KEY=你的密钥
LLM_MODEL=你的模型名称
```

启动：

```bat
streamlit run app.py
```

或在环境安装完成后双击 `run_windows.bat`。

## 8 个页面说明

| # | 页面 | 调用 MiMo | 费用 |
|---|---|---|---|
| 1 | 数据源状态 | 否 | 无 |
| 2 | 更新 accepted 论文库 | 否 | 无 |
| 3 | 补全摘要与 DOI | 否 | 无 |
| 4 | 构建 / 更新向量索引 | 否 | 无 |
| 5 | 创建筛选项目与版本 | 否 | 无 |
| 6 | 语义 + BM25 高召回粗检索 | 否 | 无 |
| 7 | MiMo 标题摘要细筛 | 是 | 有 |
| 8 | 最终结果与导出 | 否 | 无 |

## 数据源说明

| 会议 | 数据源 | 验证方法 |
|---|---|---|
| ICLR | OpenReview API（venueid 过滤） | venueid + decision 字段 |
| ICML | PMLR proceedings（仅目录） | PMLR 正式卷 |
| NeurIPS | 官方 proceedings（仅目录） | 官方 proceedings 页面 |
| AAAI | AAAI Digital Library | AAAI OJS proceedings |
| WWW | DBLP（ACM 校验） | DBLP proceedings + 轨道过滤 |
| KDD | DBLP（ACM 校验） | DBLP proceedings + 轨道过滤 |
| SIGIR | DBLP（ACM 校验） | DBLP proceedings + 轨道过滤 |

如果某年会议尚未发布 accepted list，记录为 `not_published`，不会生成假论文。

## 验证

当前轻量验证以语法编译和页面人工检查为主，不再保留测试目录。

```bat
python -m py_compile app.py database.py exporters.py llm_screening.py models.py prefilter.py
```

## 重要限制

1. accepted list 和 proceedings 页面可能改版，抓取器需要维护。
2. DBLP 目录不能完美区分全部轨道，建议抽查。
3. 标题摘要筛选不能发现只在正文实验部分出现的应用场景。
4. 系统不下载、不解析 PDF，也不会绕过付费墙、登录验证或访问限制。
5. 2026 年数据源可能尚未发布，会在页面中标记为 `not_published`。
