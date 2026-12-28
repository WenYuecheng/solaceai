-- Synthetic mapping rehearsal only. Does not enable any tenant.
INSERT INTO identity_campus(tenant_id,campus_id,name) VALUES
 ('p2-school-a','a-campus','虚构甲校区'),('p2-school-b','b-campus','虚构乙校区');
INSERT INTO identity_department(tenant_id,department_id,campus_id,name) VALUES
 ('p2-school-a','a-dept','a-campus','虚构甲院'),('p2-school-b','b-dept','b-campus','虚构乙院');
INSERT INTO identity_member(member_id,tenant_id,account_id,number,campus_id,department_id,state) VALUES
 ('p2-member-a','p2-school-a','p2-shared','S001','a-campus','a-dept','ACTIVE'),
 ('p2-member-b','p2-school-b','p2-shared','S001','b-campus','b-dept','ACTIVE');
INSERT INTO identity_grant(grant_id,member_id,role_name,campus_id,department_id,assignee_id) VALUES
 ('p2-grant-a','p2-member-a','COUNSELOR','a-campus','a-dept','p2-member-a'),
 ('p2-grant-b','p2-member-b','ADVISOR','b-campus','b-dept','p2-member-b');
