package com.solaceai.gateway;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

/** Mutually exclusive public route sets. Internal service contracts are never exposed. */
@Component
public final class GatewayRoutePolicy {
    private final String mode;
    private final boolean p3;
    private final boolean p4;
    @org.springframework.beans.factory.annotation.Autowired
    public GatewayRoutePolicy(@Value("${solace.gateway.mode:multitenant}") String mode,
            @Value("${solace.p3-enabled:false}") boolean enabled,
            @Value("${solace.p4-enabled:false}") boolean p4Enabled,
            org.springframework.core.env.Environment environment) {
        this(mode,enabled && environment.acceptsProfiles(org.springframework.core.env.Profiles.of("test","p3")),
                p4Enabled && environment.acceptsProfiles(org.springframework.core.env.Profiles.of("test","p3","p4")));
    }
    public GatewayRoutePolicy(String mode) { this(mode,false); }


    public GatewayRoutePolicy(String mode, boolean p3) {
        this(mode, p3, false);
    }
    public GatewayRoutePolicy(String mode, boolean p3, boolean p4) {
        if (!mode.equals("multitenant") && !mode.equals("legacy")) {
            throw new IllegalArgumentException("Unknown gateway mode: " + mode);
        }
        this.mode = mode;
        this.p3 = p3 && mode.equals("multitenant");
        this.p4 = this.p3 && p4;
    }

    public boolean legacyMode() { return mode.equals("legacy"); }

    public boolean identity(String method, String path) {
        if (legacyMode()) return false;
        if (method.equals("POST")) {
            return path.matches("/api/v2/identity/(?:code|email-login|email/code|email|password|setup)")
                    || path.equals("/api/v2/identity/login") || path.equals("/api/v2/identity/switch")
                    || path.equals("/api/v2/identity/logout") || path.equals("/api/v2/identity/onboard")
                    || path.equals("/api/v2/identity/accounts") || path.equals("/api/v2/identity/members")
                    || path.equals("/api/v2/identity/campuses") || path.equals("/api/v2/identity/departments")
                    || path.equals("/api/v2/identity/school-admins/grant")
                    || path.equals("/api/v2/identity/school-admins/revoke");
        }
        if (method.equals("DELETE")) return path.matches("/api/v2/identity/members/[A-Za-z0-9_-]+")
                && !path.endsWith("/export");
        if (method.equals("PUT")) return path.matches("/api/v2/identity/members/[A-Za-z0-9_-]+/roles")
                || p4 && path.equals("/api/v2/identity/duty");
        if (!method.equals("GET")) return false;
        return p4 && path.equals("/api/v2/identity/duty")
                || path.equals("/api/v2/identity/profile") || path.equals("/api/v2/identity/session") || path.equals("/api/v2/identity/members")
                || path.equals("/api/v2/identity/members/export")
                || path.matches("/api/v2/identity/members/[A-Za-z0-9_-]+");
    }

    public boolean knowledge(String method,String path) {
        if(!p3) return false;
        return switch(method) {
            case "GET" -> path.equals("/api/v2/knowledge/status") || path.equals("/api/v2/knowledge/documents") || path.equals("/api/v2/knowledge/document-content");
            case "POST" -> path.matches("/api/v2/knowledge(?:/(?:search|file|preview|backup|restore|rebuild-vector|versions/[A-Za-z0-9_-]+/(?:retry|rollback|activate|cleanup)))?");
            case "DELETE" -> path.equals("/api/v2/knowledge/documents");
            default -> false;
        };
    }
    public boolean care(String method,String path) {
        if(!p3) return false;
        if (p4 && (method.equals("GET") && path.equals("/api/admin/cases/managed")
                || method.equals("POST") && path.matches("/api/admin/cases/[A-Za-z0-9_-]+/(?:handoff|transfer)"))) return true;
        if (p4 && (method.equals("GET") && (path.equals("/api/care/risks") || path.equals("/api/care/risks/export.xlsx"))
                || method.equals("POST") && path.matches("/api/care/risks/[A-Za-z0-9_-]+/review"))) return true;
        return switch(method) {
            case "GET" -> path.equals("/api/agent/status")
                || path.matches("/api/admin/(?:tool-jobs|evaluation/runs/[a-fA-F0-9]{32}|agent-traces|run-traces(?:/[a-f0-9]{32})?|tool-audits|tool-executions(?:/audits)?|reports(?:/export)?|excel-records)")
                || path.matches("/api/admin/conversations/[A-Za-z0-9_-]+(?:/run-traces)?")
                || path.matches("/api/sessions(?:/[A-Za-z0-9_-]+)?")
                || path.equals("/api/memories") || path.equals("/api/profile/memory")
                || path.matches("/api/evidence/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+")
                || path.matches("/api/reports(?:/[A-Za-z0-9_-]+)?")
                || path.equals("/api/profile/export") || path.matches("/api/admin/cases(?:/pending|/[A-Za-z0-9_-]+/notes)?");
            case "POST" -> path.matches("/api/admin/tool-executions/[a-f0-9]{32}/recover") || path.equals("/api/chat/stream") || path.equals("/api/mcp") || path.equals("/api/memories")
                || path.equals("/api/profile/memory") || path.equals("/api/feedback")
                || path.matches("/api/reports/[A-Za-z0-9_-]+/generate")
                || path.matches("/api/admin/cases/[A-Za-z0-9_-]+/(?:assign|notes|acknowledge|close)");
            case "DELETE" -> path.matches("/api/sessions/[A-Za-z0-9_-]+")
                || path.matches("/api/(?:memories|profile/memory)/[0-9]+");
            default -> false;
        };
    }
    public boolean p3(String method,String path) { return knowledge(method,path) || care(method,path); }

    public boolean notify(String method,String path) {
        if (!p4) return false;
        return switch (method) {
            case "GET" -> path.equals("/api/v2/notifications/status") || path.equals("/api/v2/notifications/tasks") || path.equals("/api/v2/notifications/dead-letters");
            case "POST" -> path.equals("/api/v2/notifications/test") || path.matches("/api/v2/notifications/tasks/[A-Za-z0-9_-]+/resolve")
                    || path.matches("/api/v2/notifications/dead-letters/[A-Za-z0-9_-]+/retry");
            default -> false;
        };
    }
    public boolean scoped(String method,String path) {
        return p3(method,path) || notify(method,path)
                || p4 && (method.equals("PUT") || method.equals("GET")) && path.equals("/api/v2/identity/duty");
    }

    public boolean legacy(String method, String path) {
        if (!legacyMode() || path.equals("/api/v2") || path.startsWith("/api/v2/")) return false;
        return path.equals("/") || path.startsWith("/api/")
                || path.equals("/mcp") || path.startsWith("/mcp/")
                || path.equals("/sse") || path.startsWith("/sse/")
                || path.startsWith("/assets/") || path.equals("/index.html")
                || path.equals("/admin.html") || path.equals("/student.html")
                || path.equals("/styles.css") || path.equals("/app.js") || path.equals("/favicon.svg");
    }
}
