package com.solaceai.api.identity;

import java.util.List;

public final class IdentityContracts {
    private IdentityContracts() {}
    public record Session(String accountId, String tenantId, String memberId, List<ResourcePolicy.Grant> roles, List<String> tenants) {}
    public record Login(String username, String password, String tenantId) {}
    public record Switch(String tenantId) {}
    public record Onboard(String openingId, String tenantId, String accountId, String schoolCode, String schoolName) {}
    public record Member(String memberId, String accountId, String number, String campusId, String departmentId, List<ResourcePolicy.Grant> roles) {}
}
