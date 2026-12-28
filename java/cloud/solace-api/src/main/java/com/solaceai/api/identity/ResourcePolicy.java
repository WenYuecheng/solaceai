package com.solaceai.api.identity;

import java.util.Objects;

/** Authorization rules shared by resource-owning services. Grants must come from a verified identity. */
public final class ResourcePolicy {
    private ResourcePolicy() {}
    public enum Role { PLATFORM_ADMIN, SCHOOL_ADMIN, COUNSELOR, ADVISOR, STUDENT }
    public record Grant(String role, String campusId, String departmentId, String assigneeId) {}
    public record Resource(String tenantId, String campusId, String departmentId, String assigneeId) {}
    private static boolean within(String scope, String value) {
        return scope == null || Objects.equals(scope, value);
    }
    public static boolean inScope(String tenant, Grant grant, Resource resource) {
        return tenant != null && tenant.equals(resource.tenantId()) && grant != null
            && within(grant.campusId(), resource.campusId())
            && within(grant.departmentId(), resource.departmentId());
    }
    public static boolean canReadCase(String tenant, String member, Grant grant, Resource resource) {
        return inScope(tenant, grant, resource) && "COUNSELOR".equals(grant.role())
            && member != null && member.equals(grant.assigneeId()) && member.equals(resource.assigneeId());
    }
    public static boolean canReadOwn(String tenant, String member, Resource resource) {
        return tenant != null && tenant.equals(resource.tenantId()) && member != null && member.equals(resource.assigneeId());
    }
    public static boolean canManageMembers(String tenant, Grant grant, Resource resource) {
        return inScope(tenant, grant, resource) && "SCHOOL_ADMIN".equals(grant.role());
    }
    public static boolean canReadAssignment(String tenant, String member, Grant grant, Resource resource) {
        return inScope(tenant, grant, resource) && "ADVISOR".equals(grant.role())
            && member != null && member.equals(grant.assigneeId()) && member.equals(resource.assigneeId());
    }
}
