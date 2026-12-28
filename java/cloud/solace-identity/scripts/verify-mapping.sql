-- A failed assertion stops RunScript.
CREATE TABLE synthetic_assertion (ok INTEGER NOT NULL CHECK (ok=1));
INSERT INTO synthetic_assertion SELECT CASE WHEN COUNT(*)=2 THEN 1 ELSE 0 END
 FROM identity_member WHERE account_id='p2-shared' AND number='S001'
 AND tenant_id IN ('p2-school-a','p2-school-b');
INSERT INTO synthetic_assertion SELECT CASE WHEN COUNT(*)=2 THEN 1 ELSE 0 END
 FROM identity_grant WHERE grant_id IN ('p2-grant-a','p2-grant-b');
DROP TABLE synthetic_assertion;
