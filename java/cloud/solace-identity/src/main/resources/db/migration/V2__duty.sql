create table if not exists identity_duty (
 tenant_id varchar(100) not null, member_id varchar(100) not null, campus_id varchar(100),
 department_id varchar(100), enabled integer not null, starts_at bigint not null, ends_at bigint not null,
 primary key(tenant_id,member_id)
);
