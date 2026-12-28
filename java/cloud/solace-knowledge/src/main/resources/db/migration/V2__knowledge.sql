CREATE TABLE IF NOT EXISTS knowledge_document (
 tenant_id VARCHAR(100) NOT NULL, document_id VARCHAR(100) NOT NULL,
 source VARCHAR(240) NOT NULL, active_version VARCHAR(100), generation BIGINT NOT NULL DEFAULT 0, deleted BOOLEAN NOT NULL DEFAULT FALSE,
 PRIMARY KEY(tenant_id,document_id)
);
CREATE TABLE IF NOT EXISTS knowledge_version (
 tenant_id VARCHAR(100) NOT NULL, version_id VARCHAR(100) NOT NULL, document_id VARCHAR(100) NOT NULL,
 source VARCHAR(240) NOT NULL, content LONGTEXT NOT NULL, digest VARCHAR(64) NOT NULL,
 status VARCHAR(24) NOT NULL, base_generation BIGINT NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0,
 created_ms BIGINT NOT NULL DEFAULT 0,
 PRIMARY KEY(tenant_id,version_id)
);
CREATE TABLE IF NOT EXISTS knowledge_chunk_v2 (
 tenant_id VARCHAR(100) NOT NULL, version_id VARCHAR(100) NOT NULL, chunk_id VARCHAR(100) NOT NULL,
 ordinal_no INTEGER NOT NULL, parent_id VARCHAR(100) NOT NULL, parent_content LONGTEXT NOT NULL,
 content LONGTEXT NOT NULL, PRIMARY KEY(tenant_id,version_id,chunk_id)
);
