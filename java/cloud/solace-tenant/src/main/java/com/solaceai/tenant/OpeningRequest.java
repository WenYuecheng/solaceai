package com.solaceai.tenant;

import com.solaceai.tcc.BranchCommand;

public record OpeningRequest(String openingId, String tenantId, String accountId, String schoolCode, String schoolName) {
    public BranchCommand command(String branch) {
        return new BranchCommand(openingId, tenantId, accountId, branch, schoolCode, schoolName);
    }
    public void validate() {
        if (!identifier(openingId) || !identifier(tenantId) || !identifier(accountId)
                || !valid(schoolCode,100) || !valid(schoolName,200))
            throw new IllegalArgumentException("Invalid opening request");
    }
    private static boolean identifier(String s) { return s != null && s.matches("[A-Za-z0-9_-]{1,100}"); }
    private static boolean valid(String s, int max) { return s != null && !s.isBlank() && s.length() <= max; }
}
