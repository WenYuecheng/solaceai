package com.solaceai.gateway;

import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import static org.junit.jupiter.api.Assertions.*;

@ActiveProfiles("test")
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT, properties = {
        "spring.cloud.config.enabled=false",
        "spring.cloud.consul.discovery.register=false",
        "spring.cloud.consul.discovery.catalog-services-watch.enabled=false",
        "spring.cloud.consul.discovery.watch.enabled=false",
        "spring.cloud.consul.config.enabled=false",
        "spring.cloud.nacos.discovery.enabled=false",
        "spring.cloud.nacos.config.enabled=false"
})
class MultitenantGatewayHttpTest {
    static final AtomicInteger CALLS = new AtomicInteger();
    static final AtomicBoolean CLEAN = new AtomicBoolean();
    static final java.util.concurrent.atomic.AtomicReference<String> EXPECTED =
            new java.util.concurrent.atomic.AtomicReference<>();
    static final HttpServer IDENTITY = server();
    static final HttpServer CONSUL = consul();
    static final HttpClient HTTP = HttpClient.newHttpClient();
    @LocalServerPort int port;

    static HttpServer server() {
        try {
            var s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            s.createContext("/", x -> {
                CALLS.incrementAndGet();
                EXPECTED.set(x.getRequestHeaders().getFirst("X-Scope-Expected-Tenant"));
                CLEAN.set(x.getRequestHeaders().keySet().stream().noneMatch(k -> {
                    String key = k.toLowerCase(Locale.ROOT);
                    return key.startsWith("x-solace") || key.startsWith("x-tenant")
                            || key.startsWith("x-user") || key.startsWith("x-internal");
                }));
                boolean valid = "solace_scope=valid".equals(x.getRequestHeaders().getFirst("Cookie"));
                byte[] body = (valid ? "{\"ok\":true}" : "{}").getBytes(StandardCharsets.UTF_8);
                x.sendResponseHeaders(valid ? 200 : 401, body.length);
                try (var out = x.getResponseBody()) { out.write(body); }
            });
            s.start();
            return s;
        } catch (Exception e) { throw new ExceptionInInitializerError(e); }
    }

    static HttpServer consul() {
        try {
            var s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            s.createContext("/", x -> {
                String json = x.getRequestURI().getPath().equals("/v1/health/service/solace-identity")
                        ? "[{\"Node\":{\"Node\":\"test\",\"Address\":\"127.0.0.1\"},"
                          + "\"Service\":{\"ID\":\"identity\",\"Service\":\"solace-identity\","
                          + "\"Address\":\"127.0.0.1\",\"Port\":" + IDENTITY.getAddress().getPort()
                          + "},\"Checks\":[{\"Status\":\"passing\"}]}]" : "[]";
                byte[] body = json.getBytes(StandardCharsets.UTF_8);
                x.getResponseHeaders().set("Content-Type", "application/json");
                x.sendResponseHeaders(200, body.length);
                try (var out = x.getResponseBody()) { out.write(body); }
            });
            s.start();
            return s;
        } catch (Exception e) { throw new ExceptionInInitializerError(e); }
    }
    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry p) {
        p.add("spring.cloud.consul.host", () -> "127.0.0.1");
        p.add("spring.cloud.consul.port", () -> CONSUL.getAddress().getPort());
        p.add("spring.cloud.loadbalancer.cache.enabled", () -> false);
    }
    HttpResponse<String> get(String path, String cookie) throws Exception {
        var req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
                .header("Cookie", cookie).header("X-Solace-Internal-Key", "forged")
                .header("X-Tenant-Id", "other-school").header("X-User-Id", "other-user")
                .header("X-Internal-User", "forged").GET().build();
        return HTTP.send(req, HttpResponse.BodyHandlers.ofString());
    }
    @Test void onlyIdentityCanReachUpstream() throws Exception {
        int before = CALLS.get();
        for (String path : new String[]{"/api/profile", "/api/admin/cases", "/api/admin/cases/export",
                "/api/chat/stream", "/mcp", "/sse", "/admin.html", "/assets/app.js",
                "/api/v2/identity/internal", "/api/v2/tenant/onboard", "/api/v2/identity/members/123/extra"}) {
            assertTrue(get(path, "solace_scope=valid").statusCode() >= 400, path);
        }
        assertEquals(before, CALLS.get(), "Forbidden routes must not reach identity");
        assertEquals(401, get("/api/v2/identity/session", "solace_scope=invalid").statusCode());
        assertEquals(before + 1, CALLS.get());
        var valid = get("/api/v2/identity/session", "solace_scope=valid");
        assertEquals(200, valid.statusCode());
        assertEquals("no-store", valid.headers().firstValue("Cache-Control").orElse(""));
        assertTrue(CLEAN.get(), "Internal headers must be stripped");
        assertEquals(before + 2, CALLS.get());
        assertTrue(get("/api/v2/identity/session", "solace_session=legacy").statusCode() >= 400);
        assertEquals(before + 2, CALLS.get());
    }
    @Test void scopedMutationsRequireSameOriginAndPreserveConsistencyHeader() throws Exception {
        int before = CALLS.get();
        String url = "http://127.0.0.1:" + port;
        var forbidden = HttpRequest.newBuilder(URI.create(url + "/api/v2/identity/members"))
                .header("Origin", "https://evil.invalid").header("Cookie", "solace_scope=valid")
                .POST(HttpRequest.BodyPublishers.ofString("{}")).build();
        assertEquals(403, HTTP.send(forbidden, HttpResponse.BodyHandlers.ofString()).statusCode());
        assertEquals(before, CALLS.get());
        var allowed = HttpRequest.newBuilder(URI.create(url + "/api/v2/identity/members"))
                .header("Origin", url).header("Cookie", "solace_scope=valid")
                .header("X-Scope-Expected-Tenant", "school-a")
                .header("X-Solace-Internal-Key", "forged")
                .POST(HttpRequest.BodyPublishers.ofString("{}")).build();
        assertEquals(200, HTTP.send(allowed, HttpResponse.BodyHandlers.ofString()).statusCode());
        assertEquals(before + 1, CALLS.get());
        assertEquals("school-a", EXPECTED.get());
        assertTrue(CLEAN.get());
    }
    @AfterAll static void close() { CONSUL.stop(0); IDENTITY.stop(0); }
}
