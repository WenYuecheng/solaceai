package com.solaceai.tcc;

public record BranchCommand(String openingId, String tenantId, String accountId, String branch,
                            String schoolCode, String schoolName) {
    public BranchCommand(String openingId, String tenantId, String accountId, String branch) {
        this(openingId, tenantId, accountId, branch, null, null);
    }
    public BranchCommand forBranch(String name) {
        return new BranchCommand(openingId, tenantId, accountId, name, schoolCode, schoolName);
    }
}
