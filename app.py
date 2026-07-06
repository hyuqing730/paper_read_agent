from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    CONFERENCES,
    DB_PATH,
    EMBEDDING_MODEL_NAME,
    LLM_BASE_URL,
    LLM_MODEL,
    YEARS,
)
from database import (
    get_config_version,
    get_papers_needing_enrichment,
    get_vector_index_status,
    init_db,
    library_summary,
    list_config_versions,
    list_projects,
    list_screening_records,
    list_source_runs,
    load_papers,
    record_source_run,
    save_project_version,
    set_manual_review,
    update_vector_index_status,
    upsert_papers,
)
from exporters import build_export_tables, build_export_zip, csv_bytes
from llm_screening import batch_abstract_screen, configured as llm_configured
from metadata_enrichment import enrich_batch, provider_names_for_mode
from paper_sources import fetch_source_result, NoAcceptedListError, SourceError
from prefilter import high_recall_prefilter, save_prefilter_results
from utils import now_iso
from vector_store import build_index, index_status, rebuild_index, search as vector_search

st.set_page_config(page_title="PaperScout V2", page_icon="📚", layout="wide")
init_db()

st.title("PaperScout 分阶段证据筛选 Agent V2")
st.caption("七个顶会 | 2024-2026 | 论文池 + 摘要补全 | 标题摘要向量粗筛 | MiMo 标题摘要细筛 | 最终候选导出")

PAGES = [
    "1. 数据源状态",
    "2. 更新 accepted 论文库",
    "3. 补全摘要与 DOI",
    "4. 构建 / 更新向量索引",
    "5. 创建筛选项目与版本",
    "6. 语义 + BM25 高召回粗检索",
    "7. MiMo 标题摘要细筛",
    "8. 最终结果与导出",
]
page = st.sidebar.radio("功能", PAGES)


def choose_config(key: str):
    projects = list_projects()
    if not projects:
        st.warning("请先创建筛选项目。")
        return None
    labels = {f"{p['project_name']}（项目 {p['id']}）": p for p in projects}
    project_label = st.selectbox("筛选项目", list(labels), key=f"project_{key}")
    project = labels[project_label]
    versions = list_config_versions(project["id"])
    if not versions:
        st.warning("该项目还没有筛选标准版本。")
        return None
    version_labels = {f"v{v['version']} | {v['prompt_version']} | {v['created_at']}": v for v in versions}
    version_label = st.selectbox("标准版本", list(version_labels), key=f"version_{key}")
    return version_labels[version_label]


def record_table(records: list[dict], columns: list[str] | None = None):
    if not records:
        st.info("暂无记录。")
        return
    df = pd.DataFrame(records)
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    st.dataframe(df, use_container_width=True, hide_index=True)


STATUS_COLORS = {
    "success": "#d1fae5",
    "partial_success": "#fef3c7",
    "needs_verification": "#fef3c7",
    "not_published": "#e5e7eb",
    "source_blocked": "#fee2e2",
    "request_failed": "#fee2e2",
    "parser_failed": "#fee2e2",
    "empty_after_filter": "#fed7aa",
    "source_not_found": "#fee2e2",
    "unsupported": "#e5e7eb",
}


def source_status_table(records: list[dict]):
    if not records:
        st.info("暂无记录。")
        return
    df = pd.DataFrame(records)
    df["saved_count"] = df.get("saved_count", df.get("inserted_count", 0) + df.get("updated_count", 0) + df.get("skipped_count", 0))
    columns = [
        "id",
        "conference",
        "year",
        "status",
        "raw_count",
        "filtered_count",
        "saved_count",
        "source_url",
        "error_type",
        "error_message",
        "elapsed_seconds",
        "checked_at",
    ]
    df = df[[c for c in columns if c in df.columns]]

    def style_status(row):
        color = STATUS_COLORS.get(row.get("status", ""), "")
        return [f"background-color: {color}" if color else "" for _ in row]

    st.dataframe(df.style.apply(style_status, axis=1), use_container_width=True, hide_index=True)


def record_fetch_run(conf: str, year: int, result, started: str, counts: dict | None = None) -> dict:
    counts = counts or {"inserted": 0, "updated": 0, "skipped": 0}
    status = result.status
    message = result.error_message or ""
    record_source_run(
        conf,
        year,
        status,
        result.filtered_count,
        counts.get("inserted", 0),
        counts.get("updated", 0),
        counts.get("skipped", 0),
        0 if status in {"success", "partial_success", "needs_verification", "empty_after_filter"} else 1,
        message,
        started,
        source_url=result.source_url,
        http_status=result.http_status,
        raw_count=result.raw_count,
        filtered_count=result.filtered_count,
        error_type=result.error_type,
        error_message=result.error_message,
        response_content_type=result.response_content_type,
        elapsed_seconds=result.elapsed_seconds,
        adapter_name=result.adapter_name,
        adapter_version=result.adapter_version,
        checked_at=result.checked_at,
    )
    return {
        "conference": conf,
        "year": year,
        "status": status,
        "source_url": result.source_url,
        "http_status": result.http_status,
        "raw_count": result.raw_count,
        "filtered_count": result.filtered_count,
        "saved_count": counts.get("inserted", 0) + counts.get("updated", 0) + counts.get("skipped", 0),
        "inserted": counts.get("inserted", 0),
        "updated": counts.get("updated", 0),
        "skipped": counts.get("skipped", 0),
        "error_type": result.error_type or "",
        "error_message": result.error_message or "",
        "elapsed_seconds": result.elapsed_seconds,
    }


def page_info(uses_mimo: bool, has_cost: bool, processing: int, completed: int, failed: int, can_resume: bool):
    cols = st.columns(5)
    cols[0].metric("调用 MiMo", "是" if uses_mimo else "否")
    cols[1].metric("产生 API 费用", "是" if has_cost else "否")
    cols[2].metric("本次处理", processing)
    cols[3].metric("已完成", completed)
    cols[4].metric("失败", failed)
    if can_resume:
        st.caption("支持断点继续")


# =========================================================================
# PAGE 1: Data source status
# =========================================================================
if page == PAGES[0]:
    st.subheader("数据源状态")
    c1, c2, c3, c4 = st.columns(4)
    papers = load_papers()
    total = len(papers)
    with_abstract = sum(bool((p.get("abstract") or "").strip()) for p in papers)
    missing_abstract = total - with_abstract
    indexed = sum(p.get("embedding_source") in {"title_only", "title_abstract"} for p in papers)
    c1.metric("论文总数", total)
    c2.metric("有摘要", with_abstract)
    c3.metric("摘要缺失", missing_abstract)
    c4.metric("已建文本索引", indexed)
    st.markdown(f"数据库：`{DB_PATH}`")

    if llm_configured():
        st.success("MiMo / OpenAI 兼容接口已配置")
    else:
        st.warning("MiMo / OpenAI 兼容接口未配置（.env 中设置 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL）")

    summary = library_summary()
    if summary:
        st.subheader("论文库覆盖情况")
        source_status_table(summary)

    vec_status = index_status()
    if vec_status.get("chroma_available"):
        st.metric("向量库论文数", vec_status["chroma_count"])
    per_conf = vec_status.get("per_conference", [])
    if per_conf:
        st.subheader("向量索引分会议状态")
        record_table(per_conf)

    runs = list_source_runs(20)
    if runs:
        st.subheader("最近数据源运行")
        source_status_table(runs)
        failed = [r for r in runs if r.get("status") != "success"]
        if failed:
            labels = {f"{r['id']} | {r['conference']} {r['year']} | {r['status']}": r for r in failed}
            selected = st.selectbox("查看失败/待核验记录详情", list(labels), key="source_run_detail")
            st.code(labels[selected].get("error_message") or labels[selected].get("message") or "", language="text")

    st.subheader("诊断抓取")
    d1, d2 = st.columns(2)
    diag_conf = d1.selectbox("诊断会议", CONFERENCES, key="diag_conf")
    diag_year = d2.selectbox("诊断年份", YEARS, key="diag_year")
    if st.button("诊断抓取（不写入 papers）"):
        diag_result = fetch_source_result(diag_conf, int(diag_year), diagnostic=True)
        st.json({
            "conference": diag_conf,
            "year": diag_year,
            "status": diag_result.status,
            "source_url": diag_result.source_url,
            "http_status": diag_result.http_status,
            "response_content_type": diag_result.response_content_type,
            "raw_count": diag_result.raw_count,
            "filtered_count": diag_result.filtered_count,
            "error_type": diag_result.error_type,
            "error_message": diag_result.error_message,
            "elapsed_seconds": diag_result.elapsed_seconds,
            "adapter_name": diag_result.adapter_name,
            "adapter_version": diag_result.adapter_version,
            "verification_method": diag_result.verification_method,
            "accepted_verified": diag_result.accepted_verified,
            "raw_examples": diag_result.raw_examples[:5],
            "filtered_examples": diag_result.filtered_examples[:5],
        })

# =========================================================================
# PAGE 2: Update accepted paper library
# =========================================================================
elif page == PAGES[1]:
    st.subheader("更新 accepted 论文库")
    st.info("此步骤只获取论文元数据目录，不逐篇访问详情页。不调用 MiMo，不下载 PDF。每 50 篇立即写入数据库。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=True)

    c1, c2 = st.columns(2)
    conferences = c1.multiselect("会议", CONFERENCES, default=CONFERENCES)
    years = c2.multiselect("年份", YEARS, default=YEARS)
    timeout_per_group = int(c2.number_input("每组超时(秒)", 30, 600, 300, 30))

    if st.button("更新所选会议与年份", type="primary"):
        tasks = [(conf, year) for conf in conferences for year in years]
        bar = st.progress(0)
        status = st.empty()
        summary: list[dict] = []

        for index, (conf, year) in enumerate(tasks, start=1):
            started = now_iso()
            status.write(f"正在获取 {conf} {year}（{index}/{len(tasks)}）")
            try:
                fetch_result = fetch_source_result(conf, year)
                records = fetch_result.papers
                # Process in batches of 50
                batch_size = 50
                total_inserted = 0
                total_updated = 0
                total_skipped = 0
                for batch_start in range(0, len(records), batch_size):
                    batch = records[batch_start:batch_start + batch_size]
                    result = upsert_papers(batch)
                    total_inserted += result["inserted"]
                    total_updated += result["updated"]
                    total_skipped += result["skipped"]
                    status.write(f"{conf} {year}: {batch_start + len(batch)}/{len(records)} 篇已保存")
                summary.append(record_fetch_run(
                    conf,
                    year,
                    fetch_result,
                    started,
                    {"inserted": total_inserted, "updated": total_updated, "skipped": total_skipped},
                ))
            except NoAcceptedListError as exc:
                record_source_run(conf, year, "needs_verification", 0, 0, 0, 0, 0, str(exc), started, error_type="legacy_no_accepted_list", error_message=str(exc))
                summary.append({
                    "conference": conf, "year": year, "status": "needs_verification",
                    "raw_count": 0, "filtered_count": 0, "saved_count": 0, "error_type": "legacy_no_accepted_list", "error_message": str(exc),
                })
            except (SourceError, Exception) as exc:
                record_source_run(conf, year, "request_failed", 0, 0, 0, 0, 1, str(exc), started, error_type=exc.__class__.__name__, error_message=str(exc))
                summary.append({
                    "conference": conf, "year": year, "status": "request_failed",
                    "raw_count": 0, "filtered_count": 0, "saved_count": 0, "error_type": exc.__class__.__name__, "error_message": str(exc),
                })
            bar.progress(index / max(len(tasks), 1))
        status.empty()
        record_table(summary)
        st.download_button("导出本次更新状态", csv_bytes(summary), "source_update_status.csv", "text/csv")

    runs = list_source_runs(100)
    if runs:
        st.subheader("最近运行记录")
        source_status_table(runs)

# =========================================================================
# PAGE 3: Abstract and DOI enrichment
# =========================================================================
elif page == PAGES[2]:
    st.subheader("补全摘要与 DOI")
    st.write("依次尝试会议官方详情页、OpenAlex、Semantic Scholar、Crossref 和 arXiv。不调用 MiMo，不下载或解析 PDF。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=True)

    c1, c2, c3 = st.columns(3)
    conferences = c1.multiselect("会议范围", CONFERENCES, default=CONFERENCES)
    years = c2.multiselect("年份范围", YEARS, default=YEARS)
    only_missing = c3.checkbox("仅处理摘要缺失论文", True)
    rows = get_papers_needing_enrichment(conferences, years, limit=50000) if only_missing else load_papers(conferences, years, abstract_state="all")
    c4, c5 = st.columns(2)
    enrich_mode = c4.selectbox(
        "补全模式",
        ["fast", "balanced", "full"],
        index=0,
        format_func=lambda x: {
            "fast": "快速：OpenAlex + Crossref",
            "balanced": "均衡：OpenAlex + Semantic Scholar + Crossref",
            "full": "全量：官方详情 + OpenAlex + Semantic Scholar + Crossref + arXiv",
        }[x],
    )
    stop_when_found = c5.checkbox("拿到摘要后立即停止", True)
    st.caption(f"本次 provider：{', '.join(provider_names_for_mode(enrich_mode))}")
    max_items = int(st.number_input("本次最多处理", min_value=1, max_value=50000, value=min(300, max(1, len(rows))), step=100))
    st.write(f"待处理：{len(rows)} 篇")
    if st.button("开始补全元数据", type="primary", disabled=not rows):
        bar = st.progress(0)
        box = st.empty()

        def progress(index, total, stats):
            bar.progress(index / max(total, 1))
            box.json(stats)

        stats = enrich_batch(rows, progress=progress, limit=max_items, mode=enrich_mode, stop_when_abstract_found=stop_when_found)
        st.success(f"完成：{stats}")

# =========================================================================
# PAGE 4: Build / update vector index
# =========================================================================
elif page == PAGES[3]:
    st.subheader("构建 / 更新向量索引")
    st.write("使用 sentence-transformers 本机嵌入，不调用 MiMo，不产生 API 费用。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=True)
    st.caption(f"嵌入模型：{EMBEDDING_MODEL_NAME}")

    vec_status = index_status()
    if vec_status.get("chroma_available"):
        st.metric("向量库当前论文数", vec_status["chroma_count"])

    c1, c2 = st.columns(2)
    conferences = c1.multiselect("会议范围", CONFERENCES, default=CONFERENCES)
    years = c2.multiselect("年份范围", YEARS, default=YEARS)

    papers = load_papers(conferences, years)
    st.write(f"可用论文：{len(papers)} 篇（摘要和标题均可用于嵌入）")

    col1, col2 = st.columns(2)
    if col1.button("增量更新索引", type="primary", disabled=not papers):
        bar = st.progress(0)
        status = st.empty()
        total = len(papers)
        for i, p in enumerate(papers):
            build_index([p])
            if (i + 1) % 50 == 0 or i == total - 1:
                bar.progress((i + 1) / max(total, 1))
                status.write(f"已处理 {i + 1}/{total} 篇")
        status.success("增量更新完成")
        # Update status per conference/year
        for conf in conferences:
            for year in years:
                subset = [p for p in papers if p["conference"] == conf and p["year"] == year]
                if subset:
                    embedding_src = "title_abstract" if any((p.get("abstract") or "").strip() for p in subset) else "title_only"
                    update_vector_index_status(conf, year, len(subset), embedding_src, "built")

    if col2.button("重建全部索引"):
        if st.checkbox("确认重建？将删除现有索引", key="confirm_rebuild"):
            result = rebuild_index(papers)
            st.success(f"重建完成：{result}")

    db_status = get_vector_index_status()
    if db_status:
        st.subheader("索引状态")
        record_table(db_status)

# =========================================================================
# PAGE 5: Create screening project and version
# =========================================================================
elif page == PAGES[4]:
    st.subheader("创建筛选项目与不可变版本")
    st.caption("修改任何筛选标准都会生成新版本，不覆盖历史结果。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=True)

    default_prompt = "只根据标题和摘要筛选；不能根据摘要脑补正文方法；证据不足但主题相关时标为可能相关，留给人工最终确认。"
    with st.form("project_form"):
        project_name = st.text_input("项目名称")
        research_goal = st.text_area("研究目标", help="自然语言描述您想找的技术范式和研究目标。")
        include_criteria = st.text_area("纳入标准（逗号或换行分隔）")
        exclude_criteria = st.text_area("排除标准")
        c1, c2, c3 = st.columns(3)
        required = c1.text_area("必须关键词")
        optional = c2.text_area("可选关键词")
        negative = c3.text_area("负面关键词")
        c4, c5 = st.columns(2)
        synonyms = c4.text_area("同义词（每行一个）")
        abbreviations = c5.text_area("缩写（全称: 缩写）")
        method_taxonomy = st.text_area(
            "方法词表与同义词",
            help="每行格式：方法名: 同义词1, 同义词2",
        )
        c6, c7, c8 = st.columns(3)
        conferences = c6.multiselect("会议", CONFERENCES, default=CONFERENCES)
        years = c7.multiselect("年份", YEARS, default=YEARS)
        top_k = int(c8.number_input("粗检索 Top-K", 100, 10000, 500, 100))
        c9, c10, c11 = st.columns(3)
        include_no_abstract = c9.checkbox("包含无摘要论文", False)
        prefilter_limit = int(c10.number_input("预筛最大候选数", 1, 50000, 500, 100))
        prompt_version = c11.text_input("prompt_version", "v1")
        screening_prompt = st.text_area("额外筛选提示", default_prompt)
        submitted = st.form_submit_button("保存为新版本", type="primary")
    if submitted:
        if not project_name.strip():
            st.error("项目名称不能为空。")
        elif not research_goal.strip():
            st.error("至少需要填写研究目标，避免无目标筛选。")
        else:
            project_id, config_id, version, config_hash = save_project_version({
                "project_name": project_name,
                "research_goal": research_goal,
                "include_criteria": include_criteria,
                "exclude_criteria": exclude_criteria,
                "required_keywords": required,
                "optional_keywords": optional,
                "negative_keywords": negative,
                "synonyms": synonyms,
                "abbreviations": abbreviations,
                "method_taxonomy": method_taxonomy,
                "conferences": conferences,
                "years": years,
                "include_no_abstract": include_no_abstract,
                "prefilter_limit": prefilter_limit,
                "top_k": top_k,
                "screening_prompt": screening_prompt,
                "prompt_version": prompt_version,
                "model_provider": "OpenAI-compatible",
                "model_name": LLM_MODEL,
            })
            st.success(f"已保存：项目 {project_id}，配置版本 v{version}，config_version_id={config_id}。")
    projects = list_projects()
    if projects:
        st.subheader("已有版本")
        for project in projects:
            with st.expander(project["project_name"]):
                record_table(list_config_versions(project["id"]),
                             ["id", "version", "research_goal", "prompt_version", "model_name", "config_hash", "created_at"])

# =========================================================================
# PAGE 6: Semantic + BM25 high-recall prefilter
# =========================================================================
elif page == PAGES[5]:
    st.subheader("语义 + BM25 + 关键词高召回粗检索")
    st.info("使用本地语义向量 + BM25 + 关键词匹配三路加权合并。不调用 MiMo，不产生 API 费用。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=True)

    config = choose_config("recall")
    if config:
        papers = load_papers(config["conferences"], config["years"])
        st.write(f"论文库范围：{len(papers)} 篇")

        # Run semantic search first
        if st.button("运行语义搜索", type="primary", disabled=not papers):
            with st.spinner("正在执行语义向量搜索..."):
                query = f"{config.get('research_goal', '')} {config.get('required_keywords', '')} {config.get('method_taxonomy', '')}"
                semantic_results = vector_search(
                    query=query,
                    top_k=config.get("top_k", 500),
                    conference_filter=config.get("conferences"),
                    year_filter=config.get("years"),
                )
            st.success(f"语义搜索完成，找到 {len(semantic_results)} 篇候选")

            with st.spinner("正在执行 BM25 + 关键词合并..."):
                rows = high_recall_prefilter(papers, config, semantic_results)
                save_prefilter_results(config, rows)
            st.success(f"已保存 {len(rows)} 篇候选。粗检索只产生候选集，不输出最终结论。")
            record_table(
                rows[:200],
                ["conference", "year", "title", "combined_recall_score", "semantic_score", "bm25_score", "keyword_score",
                 "matched_keywords", "matched_synonyms", "prefilter_decision", "title_screen_decision", "next_check"],
            )
            st.download_button("导出粗检索候选", csv_bytes(rows), "recall_candidates.csv", "text/csv")

# =========================================================================
# PAGE 7: MiMo abstract screening
# =========================================================================
elif page == PAGES[6]:
    st.subheader("MiMo 标题摘要细筛")
    page_info(uses_mimo=True, has_cost=True, processing=0, completed=0, failed=0, can_resume=True)

    config = choose_config("abstract")
    if config:
        records = list_screening_records(config["id"])
        candidates = [r for r in records if r.get("prefilter_decision") in {"PREFILTER_INCLUDED", "PREFILTER_PENDING"}]
        missing = [r for r in candidates if not (r.get("abstract") or "").strip()]
        ready = [r for r in candidates if (r.get("abstract") or "").strip()]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("粗检索候选", len(candidates))
        c2.metric("有摘要", len(ready))
        c3.metric("无摘要（不调用 LLM）", len(missing))
        c4.metric("需新调用", len(ready))
        c5.metric("已缓存", sum(1 for r in ready if r.get("abstract_reason")))
        st.caption("无摘要论文：固定标记为'待补摘要'，不调用 MiMo，不得最终排除。")

        max_items = int(st.number_input("本次最多调用 MiMo", 1, max(1, len(ready)), min(200, max(1, len(ready)))))
        force = st.checkbox("强制重新筛选（会重复消耗 API）", False, help="二次确认：这将覆盖已有缓存结果。")
        if force:
            st.warning("已勾选强制重跑，现有缓存将被覆盖。")
        if st.button("开始/继续摘要初筛", type="primary", disabled=not ready or not llm_configured()):
            bar = st.progress(0)
            box = st.empty()

            def progress(index, total, stats):
                bar.progress(index / max(total, 1))
                box.json(stats)

            stats = batch_abstract_screen(ready[:max_items], config, progress=progress, force=force)
            st.success(str(stats))
        if not llm_configured():
            st.warning("请先在 .env 中配置 MiMo/OpenAI 兼容接口。")
        record_table(
            records,
            ["id", "conference", "year", "title", "evidence_level", "combined_recall_score",
             "abstract_screen_decision", "relevance_score", "confidence", "abstract_reason", "next_check"],
        )

# =========================================================================
# PAGE 8: Final result and export
# =========================================================================
else:
    st.subheader("最终结果与导出")
    st.info("最终候选只来自标题、摘要、向量分数和 MiMo 标题摘要细筛；本流程不下载、不解析 PDF。")
    page_info(uses_mimo=False, has_cost=False, processing=0, completed=0, failed=0, can_resume=False)

    config = choose_config("export")
    if config:
        records = list_screening_records(config["id"])
        include_decisions = {"纳入候选", "可能相关"}
        final_candidates = [
            r for r in records
            if r.get("abstract_screen_decision") in include_decisions
            or r.get("manual_decision") == "最终纳入"
            or r.get("final_decision") == "最终纳入"
        ]
        excluded = [
            r for r in records
            if r.get("abstract_screen_decision") == "排除候选"
            or r.get("manual_decision") == "最终排除"
            or r.get("final_decision") == "最终排除"
        ]
        pending = [
            r for r in records
            if not r.get("abstract_screen_decision")
            or r.get("abstract_screen_decision") == "待补摘要"
            or r.get("manual_decision") == "人工待定"
        ]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("粗筛记录", len(records))
        c2.metric("最终候选", len(final_candidates))
        c3.metric("排除候选", len(excluded))
        c4.metric("待补/待定", len(pending))

        st.markdown("#### 最终候选")
        record_table(
            final_candidates,
            ["id", "conference", "year", "title", "combined_recall_score", "abstract_screen_decision",
             "relevance_score", "confidence", "topic_match", "method_clarity", "abstract_reason", "paper_url", "doi"],
        )

        st.markdown("#### 单篇人工确认")
        review_pool = final_candidates + [r for r in pending if r not in final_candidates]
        if review_pool:
            labels = {f"[{r['id']}] {r['conference']} {r['year']} | {r['title'][:80]}": r for r in review_pool}
            label = st.selectbox("选择论文", list(labels), key="final_review_record")
            record = labels[label]
            c5, c6 = st.columns(2)
            with c5:
                st.markdown(f"**标题：** {record['title']}")
                st.markdown(f"**会议年份：** {record['conference']} {record['year']}")
                st.markdown(f"**MiMo 结论：** {record.get('abstract_screen_decision') or '—'}")
                st.markdown(f"**相关性：** {record.get('relevance_score', 0)} / 5")
                st.markdown(f"**置信度：** {record.get('confidence', 0)}")
                if record.get("paper_url"):
                    st.link_button("打开论文页面", record["paper_url"])
            with c6:
                st.text_area("摘要", record.get("abstract") or "摘要缺失", height=220, disabled=True)
                st.text_area("MiMo 理由", record.get("abstract_reason") or "", height=120, disabled=True)

            decision = st.selectbox("人工最终结论", ["人工待定", "最终纳入", "最终排除"], index=0)
            reason = st.text_area("人工理由（可短写：为什么纳入/排除/待定）")
            if st.button("保存人工最终结论", type="primary"):
                try:
                    set_manual_review(record["id"], decision, reason)
                    st.success("已保存人工结论。")
                except ValueError as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("#### 导出")
        tables = build_export_tables(config["id"])
        counts = [{"file": name, "rows": len(rows)} for name, rows in tables.items()]
        record_table(counts)
        for name, rows in tables.items():
            st.download_button(f"下载 {name}", csv_bytes(rows), name, "text/csv", disabled=not rows)
        st.download_button(
            "下载全部结果 ZIP",
            build_export_zip(config["id"]),
            f"PaperScout_{config['project_name']}_v{config['version']}_exports.zip",
            "application/zip",
            type="primary",
        )
