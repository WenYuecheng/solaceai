package com.solaceai.gateway;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class AlignmentRoutesTest {
    @Test void allowOnlyExactMethodsWithinTheSelectedDeployment() {
        var p=new GatewayRoutePolicy("multitenant",true,true);
        var legacy=new GatewayRoutePolicy("legacy",true,true);
        for(String action:new String[]{"code","email-login","email/code","email","password","setup"}) {
            String path="/api/v2/identity/"+action;
            assertTrue(p.identity("POST",path));
            assertFalse(p.identity("GET",path));
            assertFalse(legacy.identity("POST",path));
        }
        assertTrue(p.identity("GET","/api/v2/identity/profile"));
        assertTrue(p.scoped("GET","/api/v2/knowledge/status"));
        assertTrue(p.scoped("GET","/api/v2/notifications/status"));
        assertTrue(p.scoped("POST","/api/v2/notifications/test"));
        assertFalse(new GatewayRoutePolicy("multitenant",true,false).scoped("POST","/api/v2/notifications/test"));
        String id="a".repeat(32);
        for(String path:new String[]{"/api/admin/evaluation/runs/"+id,"/api/admin/tool-jobs",
                "/api/admin/run-traces/"+id,"/api/admin/conversations/"+id+"/run-traces","/api/agent/status"}) {
            assertTrue(p.care("GET",path));
            assertFalse(p.care("POST",path));
            assertFalse(legacy.care("GET",path));
        }
        assertTrue(p.care("POST","/api/admin/tool-executions/"+id+"/recover"));
        assertFalse(p.care("POST","/api/admin/tool-executions/other/recover"));
        for(String action:new String[]{"backup","restore","versions/abc/cleanup"}) {
            String path="/api/v2/knowledge/"+action;
            assertTrue(p.scoped("POST",path));
            assertFalse(p.knowledge("GET",path));
            assertFalse(legacy.knowledge("POST",path));
            assertFalse(new GatewayRoutePolicy("multitenant").knowledge("POST",path));
        }
    }
}
