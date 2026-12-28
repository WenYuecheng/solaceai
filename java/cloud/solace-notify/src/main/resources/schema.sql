create table if not exists notify_task (
 id varchar(100) primary key, tenant varchar(100) not null, event_id varchar(100) not null,
 recipient varchar(100) not null, state varchar(24) not null, attempts integer not null, failures integer not null default 0,
 lease_owner varchar(100), lease_until bigint not null, updated_at bigint not null,
 unique (tenant,event_id,recipient)
);
create table if not exists notify_audit (
 id varchar(100) primary key, tenant varchar(100) not null, task_id varchar(100) not null,
 actor varchar(100) not null, action varchar(32) not null, at_time bigint not null, evidence_ref varchar(80)
);
create table if not exists notify_dead (
 id varchar(100) primary key, tenant varchar(100) not null, event_id varchar(100) not null,
 reason varchar(32) not null, updated_at bigint not null
);

create table if not exists notify_event (
 tenant varchar(100) not null, event_id varchar(100) not null, primary key(tenant,event_id)
);

create table if not exists notify_poison (
 id varchar(100) primary key, at_time bigint not null, reason varchar(32) not null
);

create table if not exists notify_probe (
 id varchar(100) primary key, tenant varchar(100) not null, actor varchar(100) not null,
 state varchar(24) not null, created_at bigint not null, updated_at bigint not null
);
