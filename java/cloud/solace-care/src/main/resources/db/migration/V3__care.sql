create table if not exists care_checkpoint (
 tenant varchar(100) not null, member_id varchar(100) not null, session_id varchar(100) not null,
 run_id varchar(100) not null, node_name varchar(64) not null, input_key varchar(64) not null,
 node_value text not null, expires_at bigint not null,
 primary key(tenant,member_id,session_id,run_id,node_name)
);
create table if not exists care_run_trace (
 trace_id varchar(32) primary key, tenant varchar(100) not null, member_id varchar(100) not null,
 session_id varchar(100) not null, run_id varchar(100) not null, created_at bigint not null,
 unique(tenant,member_id,run_id)
);
create table if not exists care_trace_step (
 trace_id varchar(32) not null, ordinal_num integer not null, stage varchar(40) not null,
 outcome varchar(48) not null, primary key(trace_id,ordinal_num)
);
alter table care_session add column if not exists summary_covered integer default 0 not null;
alter table care_turn add column if not exists completed_version bigint default 0 not null;
