CREATE TABLE IF NOT EXISTS tcc_branch (
 opening_id VARCHAR(100) NOT NULL,
 branch_name VARCHAR(32) NOT NULL,
 xid VARCHAR(160) NOT NULL,
 branch_id BIGINT NOT NULL,
 tenant_id VARCHAR(100) NOT NULL,
 account_id VARCHAR(100) NOT NULL,
 school_code VARCHAR(100),
 school_name VARCHAR(200),
 state VARCHAR(16) NOT NULL,
 PRIMARY KEY (opening_id, branch_name)
);
CREATE TABLE IF NOT EXISTS tcc_schema_version (version_number INTEGER PRIMARY KEY);
INSERT INTO tcc_schema_version(version_number) SELECT 1 WHERE NOT EXISTS
 (SELECT 1 FROM tcc_schema_version WHERE version_number=1);
