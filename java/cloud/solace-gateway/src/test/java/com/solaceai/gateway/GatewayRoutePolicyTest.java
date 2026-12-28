package com.solaceai.gateway;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GatewayRoutePolicyTest {
    @Test void multitenantOnlyExposesIdentityContract() {
        var policy = new GatewayRoutePolicy("multitenant");
        assertTrue(policy.identity("POST", "/api/v2/identity/login"));
        assertTrue(policy.identity("GET", "/api/v2/identity/session"));
        assertTrue(policy.identity("POST", "/api/v2/identity/switch"));
        assertTrue(policy.identity("POST", "/api/v2/identity/logout"));
        assertTrue(policy.identity("GET", "/api/v2/identity/members/export"));
        assertTrue(policy.identity("GET", "/api/v2/identity/members/123"));
        for (String path : new String[]{"/api/chat/stream", "/api/admin/cases", "/api/auth/login",
                "/mcp", "/sse", "/", "/index.html", "/assets/app.js", "/api/v2/identity/internal",
                "/api/v2/identity/members/123/extra"}) {
            assertFalse(policy.identity("GET", path), path);
            assertFalse(policy.legacy("GET", path), path);
        }
        assertTrue(policy.identity("POST", "/api/v2/identity/members"));
        assertTrue(policy.identity("PUT", "/api/v2/identity/members/123/roles"));
        assertTrue(policy.identity("DELETE", "/api/v2/identity/members/123"));
        assertFalse(policy.identity("DELETE", "/api/v2/identity/members/export"));
        assertFalse(policy.identity("POST", "/api/v2/identity/internal"));
        assertFalse(policy.identity("GET", "/api/v2/identity/login"));
    }
    @Test void legacyIsExplicitAndCannotAcceptNewScope() {
        var legacy = new GatewayRoutePolicy("legacy");
        assertTrue(legacy.legacy("POST", "/api/chat/stream"));
        assertTrue(legacy.legacy("GET", "/admin.html"));
        assertFalse(legacy.identity("POST", "/api/v2/identity/login"));
        assertFalse(legacy.legacy("GET", "/api/v2/identity/session"));
        assertThrows(IllegalArgumentException.class, () -> new GatewayRoutePolicy("unknown"));
    }
}
