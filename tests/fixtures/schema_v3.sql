
            CREATE TABLE IF NOT EXISTS app_meta(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS papers(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                track TEXT NOT NULL DEFAULT '',
                acceptance_type TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                normalized_title TEXT NOT NULL,
                authors_json TEXT NOT NULL DEFAULT '[]',
                abstract TEXT NOT NULL DEFAULT '',
                abstract_source TEXT NOT NULL DEFAULT '',
                abstract_status TEXT NOT NULL DEFAULT 'missing',
                doi TEXT NOT NULL DEFAULT '',
                doi_source TEXT NOT NULL DEFAULT '',
                paper_url TEXT NOT NULL DEFAULT '',
                pdf_url TEXT NOT NULL DEFAULT '',
                pdf_source TEXT NOT NULL DEFAULT '',
                source_name TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                external_id TEXT NOT NULL DEFAULT '',
                source_note TEXT NOT NULL DEFAULT '',
                accepted_verified INTEGER NOT NULL DEFAULT 1,
                verification_method TEXT NOT NULL DEFAULT '',
                metadata_status TEXT NOT NULL DEFAULT 'METADATA_READY',
                enrichment_status TEXT NOT NULL DEFAULT 'not_started',
                enrichment_error TEXT NOT NULL DEFAULT '',
                enriched_at TEXT,
                evidence_level TEXT NOT NULL DEFAULT 'title_only',
                embedding_source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(conference, year, normalized_title)
            );
            CREATE INDEX IF NOT EXISTS idx_papers_conf_year ON papers(conference, year);
            CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
            CREATE INDEX IF NOT EXISTS idx_papers_external ON papers(external_id);
            CREATE INDEX IF NOT EXISTS idx_papers_abstract_status ON papers(abstract_status);

            CREATE TABLE IF NOT EXISTS source_runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                status TEXT NOT NULL,
                fetched_count INTEGER NOT NULL DEFAULT 0,
                inserted_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS enrichment_attempts(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                matched_title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_enrichment_paper ON enrichment_attempts(paper_id);

            CREATE TABLE IF NOT EXISTS projects(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS screening_config_versions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                research_goal TEXT NOT NULL DEFAULT '',
                include_criteria TEXT NOT NULL DEFAULT '',
                exclude_criteria TEXT NOT NULL DEFAULT '',
                required_keywords TEXT NOT NULL DEFAULT '',
                optional_keywords TEXT NOT NULL DEFAULT '',
                negative_keywords TEXT NOT NULL DEFAULT '',
                synonyms TEXT NOT NULL DEFAULT '',
                abbreviations TEXT NOT NULL DEFAULT '',
                method_taxonomy TEXT NOT NULL DEFAULT '',
                conferences_json TEXT NOT NULL DEFAULT '[]',
                years_json TEXT NOT NULL DEFAULT '[]',
                include_no_abstract INTEGER NOT NULL DEFAULT 0,
                prefilter_limit INTEGER NOT NULL DEFAULT 500,
                top_k INTEGER NOT NULL DEFAULT 500,
                screening_prompt TEXT NOT NULL DEFAULT '',
                prompt_version TEXT NOT NULL DEFAULT 'v1',
                model_provider TEXT NOT NULL DEFAULT '',
                model_name TEXT NOT NULL DEFAULT '',
                config_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(project_id, version),
                UNIQUE(project_id, config_hash)
            );
            CREATE INDEX IF NOT EXISTS idx_config_project ON screening_config_versions(project_id, version);

            CREATE TABLE IF NOT EXISTS screening_records(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                config_version_id INTEGER NOT NULL REFERENCES screening_config_versions(id) ON DELETE CASCADE,
                paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                screening_stage TEXT NOT NULL DEFAULT 'metadata',
                evidence_level TEXT NOT NULL DEFAULT 'title_only',
                next_check TEXT NOT NULL DEFAULT '',
                semantic_score REAL NOT NULL DEFAULT 0,
                bm25_score REAL NOT NULL DEFAULT 0,
                keyword_score REAL NOT NULL DEFAULT 0,
                combined_recall_score REAL NOT NULL DEFAULT 0,
                prefilter_score REAL NOT NULL DEFAULT 0,
                matched_keywords_json TEXT NOT NULL DEFAULT '[]',
                matched_synonyms_json TEXT NOT NULL DEFAULT '[]',
                prefilter_decision TEXT NOT NULL DEFAULT '',
                title_screen_decision TEXT NOT NULL DEFAULT '',
                abstract_screen_decision TEXT NOT NULL DEFAULT '',
                method_screen_decision TEXT NOT NULL DEFAULT '',
                reproducibility_decision TEXT NOT NULL DEFAULT '',
                final_decision TEXT,
                relevance_score REAL NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0,
                topic_match INTEGER NOT NULL DEFAULT 0,
                method_clarity INTEGER NOT NULL DEFAULT 0,
                abstract_matched_criteria_json TEXT NOT NULL DEFAULT '[]',
                abstract_missing_information_json TEXT NOT NULL DEFAULT '[]',
                abstract_reason TEXT NOT NULL DEFAULT '',
                abstract_model_name TEXT NOT NULL DEFAULT '',
                abstract_error TEXT NOT NULL DEFAULT '',
                manual_review_status TEXT NOT NULL DEFAULT 'not_reviewed',
                manual_decision TEXT,
                manual_reason TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(config_version_id, paper_id)
            );
            CREATE INDEX IF NOT EXISTS idx_screening_config ON screening_records(config_version_id);
            CREATE INDEX IF NOT EXISTS idx_screening_stage ON screening_records(screening_stage);

            CREATE TABLE IF NOT EXISTS vector_index_status(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                indexed_count INTEGER NOT NULL DEFAULT 0,
                embedding_source TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'not_built',
                error_message TEXT NOT NULL DEFAULT '',
                built_at TEXT,
                UNIQUE(conference, year)
            );

            CREATE TABLE IF NOT EXISTS llm_cache(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cache_key TEXT NOT NULL UNIQUE,
                result_json TEXT NOT NULL,
                model_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

ALTER TABLE source_runs ADD COLUMN source_url TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN http_status INTEGER;
ALTER TABLE source_runs ADD COLUMN raw_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE source_runs ADD COLUMN filtered_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE source_runs ADD COLUMN saved_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE source_runs ADD COLUMN error_type TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN error_message TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN response_content_type TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN elapsed_seconds REAL NOT NULL DEFAULT 0;
ALTER TABLE source_runs ADD COLUMN adapter_name TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN adapter_version TEXT NOT NULL DEFAULT '';
ALTER TABLE source_runs ADD COLUMN checked_at TEXT NOT NULL DEFAULT '';
