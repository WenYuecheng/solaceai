-- Destructive. Run only against an isolated, backed-up identity database after stopping writers.
DROP TABLE IF EXISTS identity_rate;
DROP TABLE IF EXISTS identity_challenge;
DROP TABLE IF EXISTS identity_duty;
DROP TABLE IF EXISTS identity_session;
DROP TABLE IF EXISTS identity_grant;
DROP TABLE IF EXISTS identity_member;
DROP TABLE IF EXISTS identity_department;
DROP TABLE IF EXISTS identity_campus;
DROP TABLE IF EXISTS identity_platform_role;
DROP TABLE IF EXISTS identity_account;
DROP TABLE IF EXISTS tcc_branch;
DROP TABLE IF EXISTS identity_schema_history;
