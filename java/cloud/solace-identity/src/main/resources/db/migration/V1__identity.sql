CREATE TABLE IF NOT EXISTS identity_account (
 account_id VARCHAR(100) PRIMARY KEY, username VARCHAR(100) NOT NULL UNIQUE,
 password_hash VARCHAR(100) NOT NULL, state VARCHAR(20) NOT NULL
);
CREATE TABLE IF NOT EXISTS identity_platform_role (
 account_id VARCHAR(100) PRIMARY KEY REFERENCES identity_account(account_id)
);
CREATE TABLE IF NOT EXISTS identity_campus (
 tenant_id VARCHAR(100) NOT NULL, campus_id VARCHAR(100) NOT NULL, name VARCHAR(200) NOT NULL,
 PRIMARY KEY(tenant_id,campus_id)
);
CREATE TABLE IF NOT EXISTS identity_department (
 tenant_id VARCHAR(100) NOT NULL, department_id VARCHAR(100) NOT NULL, campus_id VARCHAR(100) NOT NULL,
 name VARCHAR(200) NOT NULL, PRIMARY KEY(tenant_id,department_id), UNIQUE(tenant_id,campus_id,department_id),
 FOREIGN KEY(tenant_id,campus_id) REFERENCES identity_campus(tenant_id,campus_id)
);
CREATE TABLE IF NOT EXISTS identity_member (
 member_id VARCHAR(100) PRIMARY KEY, tenant_id VARCHAR(100) NOT NULL,
 account_id VARCHAR(100) NOT NULL REFERENCES identity_account(account_id),
 number VARCHAR(100) NOT NULL, campus_id VARCHAR(100), department_id VARCHAR(100), state VARCHAR(20) NOT NULL,
 opening_id VARCHAR(100) UNIQUE, UNIQUE(tenant_id,account_id), UNIQUE(tenant_id,number),
 FOREIGN KEY(tenant_id,campus_id) REFERENCES identity_campus(tenant_id,campus_id),
 CHECK (department_id IS NULL OR campus_id IS NOT NULL),
 FOREIGN KEY(tenant_id,campus_id,department_id) REFERENCES identity_department(tenant_id,campus_id,department_id)
);
CREATE TABLE IF NOT EXISTS identity_grant (
 grant_id VARCHAR(100) PRIMARY KEY, member_id VARCHAR(100) NOT NULL REFERENCES identity_member(member_id),
 role_name VARCHAR(32) NOT NULL CHECK (role_name IN ('SCHOOL_ADMIN','COUNSELOR','ADVISOR','STUDENT')), campus_id VARCHAR(100), department_id VARCHAR(100), assignee_id VARCHAR(100)
);
CREATE TABLE IF NOT EXISTS identity_session (
 token_hash VARCHAR(64) PRIMARY KEY, account_id VARCHAR(100) NOT NULL REFERENCES identity_account(account_id),
 tenant_id VARCHAR(100), expires_at BIGINT NOT NULL
);
