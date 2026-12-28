package com.solaceai.gateway;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class P4GatewayPolicyTest {
    @Test void routesRequireP3P4AndMultitenant() {
        var enabled = new GatewayRoutePolicy("multitenant", true, true);
        assertTrue(enabled.notify("GET", "/api/v2/notifications/tasks"));
        assertTrue(enabled.notify("GET", "/api/v2/notifications/dead-letters"));
        assertTrue(enabled.notify("POST", "/api/v2/notifications/tasks/a_1/resolve"));
        assertTrue(enabled.notify("POST", "/api/v2/notifications/dead-letters/a/retry"));
        assertTrue(enabled.identity("PUT", "/api/v2/identity/duty"));
        assertTrue(enabled.identity("GET", "/api/v2/identity/duty"));
        assertFalse(new GatewayRoutePolicy("multitenant", true).identity("PUT", "/api/v2/identity/duty"));
        assertTrue(enabled.care("GET", "/api/care/risks"));
        assertTrue(enabled.care("GET", "/api/care/risks/export.xlsx"));
        assertFalse(enabled.care("POST", "/api/care/risks/export.xlsx"));
        assertFalse(new GatewayRoutePolicy("multitenant", true).care("GET", "/api/care/risks/export.xlsx"));
        assertTrue(enabled.care("POST", "/api/care/risks/review-a/review"));
        assertTrue(enabled.care("GET", "/api/admin/cases/managed"));
        assertTrue(enabled.care("POST", "/api/admin/cases/a/handoff"));
        assertTrue(enabled.care("POST", "/api/admin/cases/a/transfer"));
        assertFalse(enabled.knowledge("GET", "/api/admin/cases/managed"));
        assertFalse(enabled.knowledge("POST", "/api/admin/cases/a/transfer"));
        assertFalse(new GatewayRoutePolicy("multitenant", true).care("POST", "/api/admin/cases/a/transfer"));
        assertFalse(enabled.notify("POST", "/api/v2/notifications/tasks"));
        assertFalse(enabled.notify("GET", "/api/v2/notifications/tasks/a/resolve"));
        assertFalse(enabled.notify("GET", "/internal/notifications/tasks"));
        assertFalse(enabled.care("POST", "/api/care/risks/a/delete"));
        assertTrue(enabled.care("POST", "/api/chat/stream"));
        assertFalse(new GatewayRoutePolicy("multitenant", true).scoped("GET", "/api/v2/notifications/tasks"));
        assertFalse(new GatewayRoutePolicy("multitenant", false, true).scoped("GET", "/api/v2/notifications/tasks"));
        assertFalse(new GatewayRoutePolicy("legacy", true, true).scoped("GET", "/api/v2/notifications/tasks"));
    }
}
