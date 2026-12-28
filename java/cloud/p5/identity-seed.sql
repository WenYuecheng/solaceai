-- Synthetic P5 only. Password: Synthetic-P2-Only!
INSERT INTO identity_account(account_id,username,password_hash,state)
SELECT 'p2-platform','p2-platform','$2y$10$PE8AVuANtnW1O9R/zZAHHOtHFAslR7w5bwV8Yqfexlu.F2o2a848S','ACTIVE'
WHERE NOT EXISTS (SELECT 1 FROM identity_account WHERE account_id='p2-platform');
INSERT INTO identity_account(account_id,username,password_hash,state)
SELECT 'p2-shared','p2-shared','$2y$10$PE8AVuANtnW1O9R/zZAHHOtHFAslR7w5bwV8Yqfexlu.F2o2a848S','ACTIVE'
WHERE NOT EXISTS (SELECT 1 FROM identity_account WHERE account_id='p2-shared');
INSERT INTO identity_platform_role(account_id)
SELECT 'p2-platform' WHERE NOT EXISTS (SELECT 1 FROM identity_platform_role WHERE account_id='p2-platform');
