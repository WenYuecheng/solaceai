create table if not exists care_session (
 tenant varchar(100) not null, member_id varchar(100) not null, session_id varchar(100) not null,
 campus varchar(100), department varchar(100), summary_text text, version_num bigint not null,
 lease_owner varchar(100), lease_until bigint not null, hidden integer not null,
 created_at bigint not null, primary key(tenant,member_id,session_id)
);
create table if not exists care_turn (
 tenant varchar(100) not null, member_id varchar(100) not null, run_id varchar(100) not null,
 session_id varchar(100) not null, digest varchar(64) not null, model_path varchar(20) not null,
 cloud_allowed integer not null, user_text text not null, state varchar(20) not null, answer_text text, evidence_json text,
 report_text text, created_at bigint not null, primary key(tenant,member_id,run_id)
);
create table if not exists care_memory (
 tenant varchar(100) not null, member_id varchar(100) not null, memory_id bigint not null,
 content_text text not null, created_at bigint not null, primary key(tenant,member_id,memory_id)
);
create table if not exists care_risk (
 tenant varchar(100) not null, member_id varchar(100) not null, run_id varchar(100) not null,
 event_id varchar(100) not null unique, source_name varchar(50) not null, created_at bigint not null,
 case_state varchar(20) not null, primary key(tenant,member_id,run_id)
);
create table if not exists care_outbox (
 event_id varchar(100) primary key, tenant varchar(100) not null, event_type varchar(50) not null,
 schema_version integer not null, state varchar(20) not null, created_at bigint not null,
 lease_owner varchar(100), lease_until bigint default 0 not null, lease_version bigint default 0 not null
);
create table if not exists care_case (
 tenant varchar(100) not null, case_id varchar(100) not null, member_id varchar(100) not null,
 run_id varchar(100) not null, campus varchar(100), department varchar(100), assignee varchar(100),
 state varchar(30) not null, created_at bigint not null, primary key(tenant,case_id),
 unique(tenant,member_id,run_id)
);
create table if not exists care_note (
 tenant varchar(100) not null, case_id varchar(100) not null, note_id varchar(100) not null,
 actor varchar(100) not null, content_text text not null, created_at bigint not null,
 primary key(tenant,case_id,note_id)
);
create table if not exists care_audit (
 audit_id varchar(100) primary key, tenant varchar(100) not null, actor varchar(100) not null,
 action_name varchar(50) not null, resource_id varchar(100) not null, created_at bigint not null
);
create table if not exists care_feedback (
 tenant varchar(100) not null, member_id varchar(100) not null, run_id varchar(100) not null,
 feedback_text text not null, primary key(tenant,member_id,run_id)
);
create table if not exists care_import (
 batch_id varchar(100) primary key, checksum varchar(64) not null, imported_at bigint not null
);
create table if not exists care_recovery_review (
 tenant varchar(100) not null, member_id varchar(100) not null, run_id varchar(100) not null,
 state varchar(20) not null, created_at bigint not null, primary key(tenant,member_id,run_id)
);
