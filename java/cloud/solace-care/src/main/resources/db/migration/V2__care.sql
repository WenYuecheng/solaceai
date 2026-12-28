create table if not exists care_case_session (
 tenant varchar(100) not null, case_id varchar(100) not null, member_id varchar(100) not null,
 session_id varchar(100) not null, primary key(tenant,case_id)
);
create index if not exists care_case_session_lookup on care_case_session(tenant,member_id,session_id);
create table if not exists care_case_event (
 tenant varchar(100) not null, event_id varchar(100) not null, case_id varchar(100) not null,
 member_id varchar(100) not null, run_id varchar(100) not null, primary key(tenant,event_id),
 unique(tenant,member_id,run_id)
);
create table if not exists care_risk_review_action (
 tenant varchar(100) not null, reference_id varchar(100) not null, actor varchar(100) not null,
 reason_text varchar(1000) not null, created_at bigint not null, primary key(tenant,reference_id)
);
create table if not exists care_contact (
 tenant varchar(100) not null, case_id varchar(100) not null, contact_id varchar(100) not null,
 actor varchar(100) not null, assignment_id varchar(100) not null, content_text text not null, created_at bigint not null,
 primary key(tenant,case_id,contact_id)
);
create table if not exists care_case_assignment (
 tenant varchar(100) not null, case_id varchar(100) not null, member_id varchar(100) not null,
 role_name varchar(30) not null, assignment_id varchar(100) not null,
 primary key(tenant,case_id)
);
create table if not exists care_case_transfer (
 tenant varchar(100) not null, transfer_id varchar(100) not null, case_id varchar(100) not null,
 actor varchar(100) not null, reference_id varchar(100) not null, created_at bigint not null,
 primary key(tenant,transfer_id)
);
