package com.solaceai.identity;

import com.solaceai.api.identity.ResourcePolicy;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ResourcePolicyTest {
    private ResourcePolicy.Grant grant(String role, String campus, String department, String assignee) {
        return new ResourcePolicy.Grant(role, campus, department, assignee);
    }
    private ResourcePolicy.Resource resource(String tenant, String campus, String department, String assignee) {
        return new ResourcePolicy.Resource(tenant, campus, department, assignee);
    }
    @Test void scopedAndAssigned() {
        var r = resource("school-a", "campus-a", "dept-a", "member-a");
        assertTrue(ResourcePolicy.canReadCase("school-a", "member-a", grant("COUNSELOR", "campus-a", "dept-a", "member-a"), r));
        assertFalse(ResourcePolicy.canReadCase("school-b", "member-a", grant("COUNSELOR", "campus-a", "dept-a", "member-a"), r));
        assertFalse(ResourcePolicy.canReadCase("school-a", "member-b", grant("COUNSELOR", "campus-a", "dept-a", "member-b"), r));
        for (String role : new String[]{"PLATFORM_ADMIN","SCHOOL_ADMIN","ADVISOR","STUDENT"})
            assertFalse(ResourcePolicy.canReadCase("school-a", "member-a", grant(role, "campus-a", "dept-a", "member-a"), r));
        assertFalse(ResourcePolicy.canReadCase("school-a", "member-a", grant("COUNSELOR", "campus-b", "dept-a", "member-a"), r));
    }

    @Test void advisorAssignmentsRequireMatchingSchoolScopeAndAssignee() {
        var assigned=resource("school-a","campus-a","dept-a","member-a");
        var advisor=grant("ADVISOR","campus-a","dept-a","member-a");
        assertTrue(ResourcePolicy.canReadAssignment("school-a","member-a",advisor,assigned));
        assertFalse(ResourcePolicy.canReadAssignment("school-b","member-a",advisor,
            resource("school-a","campus-a","dept-a","member-a")));
        assertFalse(ResourcePolicy.canReadAssignment("school-a","member-a",advisor,
            resource("school-a","campus-a","dept-b","member-a")));
        assertFalse(ResourcePolicy.canReadAssignment("school-a","member-a",advisor,
            resource("school-a","campus-a","dept-a","member-b")));
        assertFalse(ResourcePolicy.canReadAssignment("school-a","member-a",
            grant("SCHOOL_ADMIN","campus-a","dept-a","member-a"),assigned));
    }
    @Test void studentOwnDataRequiresSchoolAndMember() {
        var own=resource("school-a","campus-a","dept-a","member-a");
        assertTrue(ResourcePolicy.canReadOwn("school-a","member-a",own));
        assertFalse(ResourcePolicy.canReadOwn("school-b","member-a",own));
        assertFalse(ResourcePolicy.canReadOwn("school-a","member-b",own));
        assertFalse(ResourcePolicy.canReadOwn("school-a",null,own));
        assertFalse(ResourcePolicy.canReadOwn("school-a","member-a",resource("school-a","campus-a","dept-a",null)));
    }
    @Test void memberManagementRequiresSchoolAdminAndMatchingScope() {
        var admin=grant("SCHOOL_ADMIN","campus-a","dept-a",null);
        var member=resource("school-a","campus-a","dept-a","member-a");
        assertTrue(ResourcePolicy.canManageMembers("school-a",admin,member));
        assertFalse(ResourcePolicy.canManageMembers("school-b",admin,member));
        assertFalse(ResourcePolicy.canManageMembers("school-a",admin,resource("school-a","campus-b","dept-a","member-a")));
        assertFalse(ResourcePolicy.canManageMembers("school-a",admin,resource("school-a","campus-a","dept-b","member-a")));
        for(String role:new String[]{"PLATFORM_ADMIN","COUNSELOR","ADVISOR","STUDENT"})
            assertFalse(ResourcePolicy.canManageMembers("school-a",grant(role,null,null,null),member));
        assertFalse(ResourcePolicy.canManageMembers("school-a",null,member));
    }
}
