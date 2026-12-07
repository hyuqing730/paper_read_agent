# PaperScout

可追溯的会议论文检索与**标题摘要筛选**工具，提供 Python 核心、JSON CLI、Streamlit 界面和 Codex skill。
支持 AAAI、WWW、KDD、ICLR、NeurIPS、ICML、SIGIR。保留既有数据源适配器；具体会议年份的覆盖取决于源站。
本项目不下载、解析或核验 PDF 正文，不把摘要筛选当作全文精读。

## 安装

需要 Python 3.11 或 3.12（CI 覆盖这两个版本）。在仓库根目录创建虚拟环境：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

按需安装界面或语义检索依赖：

```bash
python -m pip install -e '.[ui]'
python -m pip install -e '.[semantic]'
# 或完整环境
python -m pip install -r requirements.txt
```

基础 CLI 支持抓取、元数据补全、BM25/关键词检索和 LLM 筛选。语义模式额外使用 sentence-transformers 与 Chroma；未安装 Chroma 时向量模块可以使用 NumPy 文件索引。
首次语义检索可能下载嵌入模型，耗时和内存取决于本机环境。

复制 `.env.example` 为 `.env`，按实际服务设置 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`。
仅使用零新增调用的检索时不需要模型 API 密钥。API 兼容性及服务费用由提供方决定。

```bash
paper-scout doctor
# 所有命令也可以用 python -m paper_scout 代替 paper-scout
```

`doctor` 不联网，不打印密钥，只检查依赖与配置是否存在。
默认读**当前工作目录**的 `.env`，把数据写入 `data/`；可用 `.env.example` 中的环境变量指定绝对路径。
不会在 Python 安装目录或 skill 文件夹中创建数据库。

## CLI 工作流

编辑 `examples/research.yaml`，确定研究目标、会议、年份与标准。
默认示例为 `retrieval: hybrid`，需要语义依赖；明确选择词法检索时可改为 `retrieval: lexical`。

```bash
# 首次建库：更新会议目录，最多补全 100 篇缺失摘要，不发起新的模型筛选
paper-scout run --config examples/research.yaml --refresh-sources --enrich-limit 100 --max-new-calls 0

# 读取返回的 run_id，继续筛选；每轮最多尝试 100 篇新的模型筛选
paper-scout resume --run-id <run_id> --max-new-calls 100
paper-scout status --run-id <run_id>
paper-scout export --run-id <run_id> --output ./exports
```

已有论文库时省略 `--refresh-sources`。`run --output ./results` 会创建 `results/<run_id>/`。
每次命令 stdout 输出 JSON，运行日志走 stderr。错误返回退出码 1，并尽可能提供可恢复的 run_id。
`awaiting_screening` 返回 0，含义是本轮预算用尽，仍有待筛论文。

`--max-new-calls` 默认 0；计数单位是论文筛选尝试，缓存及缺摘要不消耗额度。
底层 SDK 有有限网络重试，因此这不是 HTTP 请求数量或金额的精确上限。
同一数据库应由一个工作流写入者使用；本版本不提供多进程任务队列或后台调度。

阶段：采集 → 补摘要 → 建/更新索引（hybrid）→ 粗检索 → LLM 筛选 → 导出。
阶段完成后保存检查点，成功的单篇筛选立即入库；中断后成功缓存会复用。
如果论文库内容或模型发生变化，resume 要求新建运行；已有快照仍可导出。
筛选条件变化自动创建新的不可变配置版本。

状态：

| 状态 | 含义 / 后续动作 |
| --- | --- |
| awaiting_screening | 仍有未调用论文，使用 resume 增加本轮额度 |
| screening_failed | 调用或输出校验失败，解决原因后 resume |
| needs_metadata | 存在缺摘要论文，补全后创建新运行 |
| failed | 查看 error；依赖、源站或语料变化需要处理 |
| completed | 可筛候选已处理；不等于人工确认或全文核验 |

## 结果与证据

每次运行输出 4 张 CSV、`paperscout.zip` 和 `run.json`：

1. `01_candidates_high_recall.csv`：完整粗检索记录。
2. `02_screening_needed.csv`：待筛、缺摘要、技术失败及人工待定。
3. `03_final_title_abstract_candidates.csv`：人工优先后的纳入候选和可能相关。
4. `04_decisions_and_exclusions.csv`：排除与人工判断审计。

不同表可以重叠；互斥统计使用 `effective_decision`。
人工排除不会继续出现在有效候选中。缺摘要和技术失败不产生学术上的排除。
每个新模型结论必须包含实际输入中的原文引用；程序验证引用存在，语义支持是否充分仍需人工判断。
记录完整输入指纹、配置/提示词版本、模型、摘要来源和截断标记。模型 confidence 是自评，不能当作校准概率。

缓存包含完整摘要、标题、实际输入、模型端点、提示词与输出 schema；摘要后半段变化也会失效。
向量增量更新按文本变化重新嵌入，索引按模型名称隔离。
候选上限是软限制，强匹配及缺摘要记录可超出上限；不声称已经通过评测证明高召回。

`export` 复制指定运行保存的快照，不会用当前数据库重新生成旧运行结果。
若在界面完成人工复核，界面导出反映最新结果；需要更新某个运行快照时显式 resume 该运行。

## Streamlit

```bash
python -m streamlit run app.py
```

保留原有八个页面，采集、建索引、检索、筛选和结果判定共用核心服务。
人工复核入口可以选择全部记录，包括被模型排除的论文。

兼容保留 `python build_vector_index.py` 和 `python source_native_enrichment.py` 入口。
Python 内部模块已迁入 `paper_scout` 包；旧代码的 `from database import ...` 需改成 `from paper_scout.database import ...`。

## Codex skill

可安装目录为 `skills/paper-scout/`，入口是 `SKILL.md`。
skill 包含流程、触发范围、CLI 参考和筛选规范，应用代码只维护在 Python 包中。
先安装上述 Python 包，再将整个 skill 文件夹安装到所用宿主的技能目录。
例如通过 Codex 的 skill-installer 从本仓库的 `skills/paper-scout` 子目录安装；宿主的具体发现路径以其当前说明为准。

示例请求：

> 使用 $paper-scout 筛选 ICLR、NeurIPS 2024–2025 年自监督图异常检测论文，最多新增 100 次论文筛选，给我带证据的候选清单。

skill 不包含 API 密钥、模型权重或论文数据库，也不会自动扩展付费上限。
安装 skill 不等于安装 Python 运行依赖。打包后的 skill 文件夹可以独立复制，但运行仍需本工具。

## 从旧版迁移

1. 停止旧版进程，备份现有 SQLite 数据库及相关 WAL/SHM 文件（或使用 SQLite backup）。
2. 安装新包，把 `PAPERSCOUT_DB_PATH` 指向原 `paper_scout_v2.db`。
3. 首次初始化执行 schema v4 迁移，保留论文、项目、人工记录及旧模型结果。迁移只执行一次。
4. 旧模型判断标为 `legacy`，显示为待重新验证，不作为可信缓存；原始字段保留供审计。
5. 新索引按模型名称命名，首次需要重建；旧索引文件不主动删除。

不要让旧版程序继续写已经迁移的数据库。迁移没有自动降级脚本；需要回退时使用备份。
仓库内 `data/raw_sources/` 是原项目保留的本地源数据，不代表已核验完整覆盖。

## 开发与验证

```bash
python -m pip install -e '.[dev,ui]'
python -m pytest -q
python -m pyflakes src tests app.py build_vector_index.py source_native_enrichment.py
python -m compileall -q src app.py
python -m build
```

测试使用临时数据库、固定样本和模拟模型/向量/数据源，不访问真实 API，不下载模型，不产生模型费用。
覆盖缓存失效、续跑额度、失败重试、引用校验、人工优先、缺摘要、v3 迁移、CLI 端到端、增量索引和八个页面渲染。
CI 配置在 `.github/workflows/checks.yml`。

项目结构：`src/paper_scout` 核心与 CLI；`app.py` 界面；`skills/paper-scout` 技能；`tests` 离线测试；`examples` 配置示例。
源站抓取、真实模型质量与真实嵌入模型下载/推理仍需在目标环境验证。标题摘要筛选不能发现只在正文中描述的方法或实验。
