CREATE TABLE IF NOT EXISTS knowledge_space (
 tenant_id VARCHAR(100) PRIMARY KEY,
 opening_id VARCHAR(100) NOT NULL UNIQUE,
 state VARCHAR(16) NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_schema_version (version_number INTEGER PRIMARY KEY);
INSERT INTO knowledge_schema_version(version_number) SELECT 1 WHERE NOT EXISTS
 (SELECT 1 FROM knowledge_schema_version WHERE version_number=1);
