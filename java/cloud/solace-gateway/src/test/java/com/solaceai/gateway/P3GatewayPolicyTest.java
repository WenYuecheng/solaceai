package com.solaceai.gateway;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class P3GatewayPolicyTest {
    @Test void explicitMultitenantOnlyAndExactMethods() {
        var enabled=new GatewayRoutePolicy("multitenant",true);
        assertTrue(enabled.knowledge("POST","/api/v2/knowledge/versions/abc/retry"));
        assertTrue(enabled.care("POST","/api/chat/stream"));
        assertTrue(enabled.care("GET","/api/admin/cases/pending"));
        assertFalse(enabled.care("GET","/api/chat/stream"));
        assertFalse(enabled.knowledge("GET","/api/v2/knowledge"));
        assertFalse(enabled.knowledge("POST","/api/v2/knowledge/versions/abc/private"));
        assertFalse(enabled.p3("POST","/internal/knowledge/search"));
        assertFalse(enabled.p3("GET","/api/admin/knowledge/documents"));
        assertFalse(enabled.p3("POST","/mcp"));
        assertFalse(new GatewayRoutePolicy("multitenant").p3("POST","/api/chat/stream"));
        assertFalse(new GatewayRoutePolicy("legacy",true).p3("POST","/api/chat/stream"));
    }
}
