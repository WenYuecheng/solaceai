package com.solaceai.gateway;

import java.util.Locale;
import java.util.Set;
import com.solaceai.framework.governance.SentinelResources;
import com.alibaba.csp.sentinel.slots.block.BlockException;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

@Component
public class BoundaryFilter implements GlobalFilter, Ordered {
    private static final Set<String> PUBLIC = Set.of(
            "/api/auth/login", "/api/auth/code", "/api/auth/email-login", "/api/auth/logout");
    private static final Set<String> READ = Set.of("GET", "HEAD", "OPTIONS");
    private final GatewayRoutePolicy policy;
    public BoundaryFilter(GatewayRoutePolicy policy) { this.policy = policy; }
    @Override public int getOrder() { return -100; }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        var request = exchange.getRequest();
        var headers = request.getHeaders();
        String path = request.getPath().value();
        String raw = request.getURI().getRawPath().toLowerCase(Locale.ROOT);
        if (raw.contains("%2f") || raw.contains("%5c") || raw.contains("%2e") || raw.contains("%25")
                || path.contains("\\") || path.contains(";") || path.contains("//")
                || path.contains("/../") || path.contains("/./")) {
            return reject(exchange, HttpStatus.BAD_REQUEST);
        }
        String method = request.getMethod().name();
        if (policy.legacyMode() && request.getCookies().containsKey("solace_scope")) {
            return reject(exchange, HttpStatus.UNAUTHORIZED);
        }
        if (!policy.legacyMode() && request.getCookies().containsKey("solace_session")) {
            return reject(exchange, HttpStatus.UNAUTHORIZED);
        }
        boolean p3=policy.scoped(method,path);
        if(p3) {
            exchange.getResponse().beforeCommit(() -> {
                exchange.getResponse().getHeaders().setCacheControl("no-store");
                return Mono.empty();
            });
            var cookies=request.getCookies().get("solace_scope");
            var tenants=headers.get("X-Scope-Expected-Tenant");
            if(cookies==null || cookies.size()!=1 || cookies.getFirst().getValue().isBlank()
                    || tenants==null || tenants.size()!=1 || tenants.getFirst().isBlank())
                return reject(exchange,HttpStatus.UNAUTHORIZED);
            if(!READ.contains(method)) {
                String origin=headers.getOrigin();
                String sameOrigin=request.getURI().getScheme()+"://"+request.getURI().getRawAuthority();
                if(!sameOrigin.equals(origin) || "cross-site".equalsIgnoreCase(headers.getFirst("Sec-Fetch-Site")))
                    return reject(exchange,HttpStatus.FORBIDDEN);
            }
        }
        boolean identity = policy.identity(method, path);
        boolean protectedPath = !identity && !p3 && (path.startsWith("/api/") && !PUBLIC.contains(path)
                || path.equals("/mcp") || path.startsWith("/mcp/")
                || path.equals("/sse") || path.startsWith("/sse/"));
        boolean authorization = headers.containsHeader("Authorization");
        boolean cookie = request.getCookies().containsKey("solace_session");
        if (protectedPath && !authorization && !cookie) {
            return reject(exchange, HttpStatus.UNAUTHORIZED);
        }
        // Legacy validates the actual credentials, roles and setup state on every request.
        // Origin validation is repeated by the legacy application for mutations.
        if (!READ.contains(method) && "cross-site".equalsIgnoreCase(headers.getFirst("Sec-Fetch-Site"))) {
            return reject(exchange, HttpStatus.FORBIDDEN);
        }
        boolean browser = headers.containsHeader("Origin") || headers.containsHeader("Sec-Fetch-Site");
        if (!READ.contains(method) && (identity || path.startsWith("/api/auth/") || cookie && !authorization || browser)) {
            String origin = headers.getOrigin();
            String sameOrigin = request.getURI().getScheme() + "://" + request.getURI().getRawAuthority();
            if (origin == null ? !"SolaceAI".equals(headers.getFirst("X-Requested-With"))
                    : !origin.equals(sameOrigin)) {
                return reject(exchange, HttpStatus.FORBIDDEN);
            }
        }
        if (identity || p3) {
            exchange.getResponse().beforeCommit(() -> {
                exchange.getResponse().getHeaders().setCacheControl("no-store");
                if(p3 && path.equals("/api/chat/stream")) exchange.getResponse().getHeaders().set("X-Accel-Buffering","no");
                return Mono.empty();
            });
        }
        var clean = request.mutate().headers(h -> {
            if (identity || p3) h.remove("Authorization");
            for (String key : Set.copyOf(h.headerNames())) {
                String lower = key.toLowerCase(Locale.ROOT);
                if ((lower.startsWith("x-scope-") && !lower.equals("x-scope-expected-tenant"))
                        || lower.equals("x-solace") || lower.startsWith("x-solace-")
                        || lower.equals("x-internal") || lower.startsWith("x-internal-") || lower.equals("x-user") || lower.startsWith("x-user-")
                        || lower.equals("x-tenant") || lower.startsWith("x-tenant-") || lower.equals("x-role") || lower.equals("x-roles") || lower.startsWith("x-role-")
                        || lower.equals("x-campus") || lower.startsWith("x-campus-")
                        || lower.equals("x-school") || lower.startsWith("x-school-")
                        || lower.equals("x-principal") || lower.startsWith("x-principal-")
                        || lower.startsWith("x-forwarded-") || lower.equals("sw8") || lower.startsWith("sw8-")
                        || lower.equals("traceparent") || lower.equals("tracestate") || lower.equals("baggage")
                        || lower.equals("x-real-ip") || lower.equals("forwarded")) {
                    h.remove(key);
                }
            }
        }).build();
        var next = exchange.mutate().request(clean).build();
        String resource = (path.startsWith("/api/admin/alerts") || path.startsWith("/api/admin/cases")
                || path.startsWith("/api/admin/mail/alerts")) ? SentinelResources.ALERT
                : path.startsWith("/api/chat/") ? SentinelResources.MODEL : SentinelResources.READ;
        return SentinelResources.guardMono(resource, () -> chain.filter(next))
                .onErrorResume(BlockException.class, error -> reject(next, HttpStatus.TOO_MANY_REQUESTS));
    }

    private Mono<Void> reject(ServerWebExchange exchange, HttpStatus status) {
        exchange.getResponse().setStatusCode(status);
        return exchange.getResponse().setComplete();
    }
}
