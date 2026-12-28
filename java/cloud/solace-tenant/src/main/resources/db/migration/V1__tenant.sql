CREATE TABLE IF NOT EXISTS school (
 tenant_id VARCHAR(100) PRIMARY KEY,
 opening_id VARCHAR(100) NOT NULL UNIQUE,
 school_code VARCHAR(100) NOT NULL UNIQUE,
 school_name VARCHAR(200) NOT NULL,
 state VARCHAR(16) NOT NULL
);
CREATE TABLE IF NOT EXISTS opening (
 opening_id VARCHAR(100) PRIMARY KEY,
 tenant_id VARCHAR(100) NOT NULL,
 account_id VARCHAR(100) NOT NULL,
 school_code VARCHAR(100) NOT NULL,
 school_name VARCHAR(200) NOT NULL,
 xid VARCHAR(160),
 attempt_token VARCHAR(100),
 lease_until BIGINT,
 state VARCHAR(24) NOT NULL
);
CREATE TABLE IF NOT EXISTS opening_branch (
 opening_id VARCHAR(100),
 branch_name VARCHAR(32),
 xid VARCHAR(160) NOT NULL,
 branch_id BIGINT NOT NULL,
 PRIMARY KEY(xid,branch_id),
 UNIQUE(opening_id,branch_name)
);
CREATE TABLE IF NOT EXISTS tenant_schema_version (version_number INTEGER PRIMARY KEY);
INSERT INTO tenant_schema_version(version_number) SELECT 1 WHERE NOT EXISTS
 (SELECT 1 FROM tenant_schema_version WHERE version_number=1);
