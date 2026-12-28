-- Synthetic only. Never run against an existing database.
INSERT INTO identity_account(account_id,username,password_hash,state) VALUES
 ('p2-platform','p2-platform','$2y$10$PE8AVuANtnW1O9R/zZAHHOtHFAslR7w5bwV8Yqfexlu.F2o2a848S','ACTIVE'),
 ('p2-shared','p2-shared','$2y$10$PE8AVuANtnW1O9R/zZAHHOtHFAslR7w5bwV8Yqfexlu.F2o2a848S','ACTIVE');
INSERT INTO identity_platform_role(account_id) VALUES ('p2-platform');
