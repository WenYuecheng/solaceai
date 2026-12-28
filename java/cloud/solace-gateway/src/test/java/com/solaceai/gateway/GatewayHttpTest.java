package com.solaceai.gateway;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import com.solaceai.framework.governance.RuleSnapshot;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import static org.junit.jupiter.api.Assertions.*;

@ActiveProfiles("test")
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT, properties = {
        "solace.gateway.mode=legacy",
        "spring.cloud.config.enabled=false",
        "spring.cloud.consul.discovery.register=false",
        "spring.cloud.consul.discovery.query-passing=true",
        "spring.cloud.consul.discovery.catalog-services-watch.enabled=false",
        "spring.cloud.consul.discovery.watch.enabled=false",
        "spring.cloud.consul.config.enabled=false",
        "spring.cloud.nacos.discovery.enabled=false",
        "spring.cloud.nacos.config.enabled=false"
})
class GatewayHttpTest {
    static final AtomicBoolean SECOND = new AtomicBoolean(true);
    static final AtomicBoolean SLOW = new AtomicBoolean(false);
    static final AtomicInteger POSTS = new AtomicInteger();
    static final CountDownLatch CANCELLED = new CountDownLatch(1);
    static final HttpServer FIRST = server(0);
    static final HttpServer OTHER = server(1);
    static final HttpServer CONSUL = consul();
    static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(3)).build();

    @LocalServerPort int port;
    @Autowired RuleSnapshot rules;

    static HttpServer start() throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r);
            t.setDaemon(true);
            return t;
        }));
        return server;
    }

    static void reply(HttpExchange x, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        x.getResponseHeaders().set("Content-Type", "application/json");
        x.sendResponseHeaders(status, bytes.length);
        try (var out = x.getResponseBody()) { out.write(bytes); }
    }

    static HttpServer server(int id) {
        try {
            HttpServer s = start();
            s.createContext("/", x -> {
                String path = x.getRequestURI().getPath();
                if (x.getRequestMethod().equals("POST")) POSTS.incrementAndGet();
                if (path.equals("/api/chat/drop")) {
                    x.close();
                } else if ("Basic aW52YWxpZA==".equals(x.getRequestHeaders().getFirst("Authorization"))) {
                    reply(x, 401, "{\"detail\":\"Bad credentials\"}");
                } else if (path.equals("/actuator/health")) {
                    if (SLOW.get()) {
                        try { Thread.sleep(3500); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                    }
                    reply(x, 200, "{\"status\":\"UP\"}");
                } else if (path.equals("/api/chat/stream")) {
                    x.getResponseHeaders().set("Content-Type", "text/event-stream");
                    x.sendResponseHeaders(200, 0);
                    try (var out = x.getResponseBody()) {
                        out.write("data: first\n\n".getBytes(StandardCharsets.UTF_8));
                        out.flush();
                        for (int i = 0; i < 200; i++) {
                            Thread.sleep(50);
                            out.write(": heartbeat\n\n".getBytes(StandardCharsets.UTF_8));
                            out.flush();
                        }
                    } catch (IOException e) {
                        CANCELLED.countDown();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                } else {
                    String forged = x.getRequestHeaders().getFirst("X-Internal-User");
                    String user = x.getRequestHeaders().getFirst("X-User-Id");
                    String rid = x.getRequestHeaders().getFirst("X-Request-Id");
                    String sw8 = x.getRequestHeaders().getFirst("sw8");
                    String roles = x.getRequestHeaders().getFirst("X-Roles");
                    boolean schoolHeaders = x.getRequestHeaders().keySet().stream().anyMatch(k -> {
                        String name = k.toLowerCase(java.util.Locale.ROOT);
                        return name.startsWith("x-campus-") || name.startsWith("x-school-")
                                || name.startsWith("x-principal-");
                    });
                    reply(x, 200, "{\"instance\":" + id + ",\"clean\":"
                            + (forged == null && user == null && sw8 == null && roles == null && !schoolHeaders) + ",\"requestId\":\"" + rid + "\"}");
                }
            });
            s.start();
            return s;
        } catch (IOException e) { throw new ExceptionInInitializerError(e); }
    }

    static HttpServer consul() {
        try {
            HttpServer s = start();
            s.createContext("/", x -> {
                if (x.getRequestURI().getPath().equals("/v1/health/service/solace-legacy")) {
                    String first = instance("one", FIRST.getAddress().getPort());
                    String second = instance("two", OTHER.getAddress().getPort());
                    reply(x, 200, "[" + first + (SECOND.get() ? "," + second : "") + "]");
                } else {
                    reply(x, 200, "[]");
                }
            });
            s.start();
            return s;
        } catch (IOException e) { throw new ExceptionInInitializerError(e); }
    }

    static String instance(String id, int port) {
        return "{\"Node\":{\"Node\":\"" + id + "\",\"Address\":\"127.0.0.1\"},"
                + "\"Service\":{\"ID\":\"" + id + "\",\"Service\":\"solace-legacy\","
                + "\"Address\":\"127.0.0.1\",\"Port\":" + port + "},"
                + "\"Checks\":[{\"Status\":\"passing\"}]}";
    }

    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry p) {
        p.add("spring.cloud.consul.host", () -> "127.0.0.1");
        p.add("spring.cloud.consul.port", () -> CONSUL.getAddress().getPort());
        p.add("solace.gateway.allowed-origins", () -> "http://localhost:5173");
        p.add("spring.cloud.loadbalancer.cache.enabled", () -> false);
    }

    HttpRequest.Builder request(String path) {
        return HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
                .timeout(Duration.ofSeconds(8));
    }

    HttpResponse<String> send(HttpRequest.Builder b) throws Exception {
        return HTTP.send(b.build(), HttpResponse.BodyHandlers.ofString());
    }

    @Test
    void discoveryRemovalAndBoundary() throws Exception {
        SECOND.set(true);
        var seen = new java.util.HashSet<Integer>();
        for (int i = 0; i < 8; i++) {
            var r = send(request("/api/probe").header("Authorization", "Basic dGVzdDp0ZXN0")
                    .header("X-Internal-User", "forged").header("X-User-Id", "forged")
                    .header("X-Request-Id", "forged").header("sw8", "forged").header("X-Roles", "admin")
                    .header("X-Campus-Id", "forged").header("X-School-Id", "forged")
                    .header("X-Principal-Id", "forged"));
            assertEquals(200, r.statusCode());
            assertTrue(r.body().contains("\"clean\":true"));
            assertFalse(r.body().contains("forged"));
            assertTrue(r.body().contains(r.headers().firstValue("X-Request-Id").orElseThrow()));
            seen.add(r.body().contains("\"instance\":0") ? 0 : 1);
        }
        assertEquals(2, seen.size());
        long removedAt = System.nanoTime();
        SECOND.set(false);
        for (int i = 0; i < 4; i++) {
            var r = send(request("/api/probe").header("Authorization", "Basic dGVzdDp0ZXN0"));
            assertTrue(r.body().contains("\"instance\":0"));
        }
        System.out.println("Consul stub removal, four requests completed ms="
                + Duration.ofNanos(System.nanoTime() - removedAt).toMillis());
        SECOND.set(true);
        assertEquals(404, send(request("/h2-console/")).statusCode());
        assertEquals(401, send(request("/api/probe")).statusCode());
        assertEquals(401, send(request("/api/probe").header("Authorization", "Basic aW52YWxpZA==")).statusCode());
        assertEquals(403, send(request("/api/probe").header("Cookie", "solace_session=test")
                .POST(HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(403, send(request("/api/probe").header("Authorization", "Basic dGVzdDp0ZXN0")
                .header("Sec-Fetch-Site", "cross-site").POST(HttpRequest.BodyPublishers.noBody())).statusCode());
    }

    @Test
    void corsAndFeignTimeout() throws Exception {
        var preflight = send(request("/api/chat/stream").header("Origin", "http://localhost:5173")
                .header("Access-Control-Request-Method", "GET").method("OPTIONS", HttpRequest.BodyPublishers.noBody()));
        assertEquals(200, preflight.statusCode());
        assertEquals("http://localhost:5173", preflight.headers().firstValue("Access-Control-Allow-Origin").orElse(""));
        assertEquals(200, send(request("/api/probe").header("Origin", "http://localhost:5173")
                .header("Authorization", "Basic dGVzdDp0ZXN0")).statusCode());
        assertEquals(200, send(request("/api/probe").header("Origin", "http://localhost:5173")
                .header("Access-Control-Request-Method", "HEAD").method("OPTIONS", HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(403, send(request("/api/chat/stream").header("Origin", "https://evil.invalid")
                .header("Access-Control-Request-Method", "POST").method("OPTIONS", HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(403, send(request("/api/chat/stream").header("Origin", "http://localhost:5173")
                .header("Access-Control-Request-Method", "POST").method("OPTIONS", HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(403, send(request("/api/probe").header("Origin", "http://localhost:5173")
                .header("Cookie", "solace_session=test").POST(HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(200, send(request("/api/probe").header("Origin", "http://127.0.0.1:" + port)
                .header("Cookie", "solace_session=test").POST(HttpRequest.BodyPublishers.noBody())).statusCode());
        assertEquals(200, send(request("/gateway/legacy-health")).statusCode());
        SLOW.set(true);
        long start = System.nanoTime();
        try {
            assertEquals(503, send(request("/gateway/legacy-health")).statusCode());
            long elapsed = Duration.ofNanos(System.nanoTime() - start).toMillis();
            System.out.println("Feign slow response timeout ms=" + elapsed);
            assertTrue(elapsed < 3200);
        } finally { SLOW.set(false); }
    }

    @Test
    void streamFlushesAndCancelsWithoutReplay() throws Exception {
        int before = POSTS.get();
        long start = System.nanoTime();
        var response = HTTP.send(request("/api/chat/stream").header("Cookie", "solace_session=test")
                .header("X-Requested-With", "SolaceAI").POST(HttpRequest.BodyPublishers.noBody()).build(),
                HttpResponse.BodyHandlers.ofInputStream());
        assertEquals(200, response.statusCode());
        var in = response.body();
        try {
            assertEquals("data: first\n\n", new String(in.readNBytes(13), StandardCharsets.UTF_8));
            long firstMillis = Duration.ofNanos(System.nanoTime() - start).toMillis();
            assertTrue(firstMillis < 4000);
            assertEquals(": heartbeat\n\n: heartbeat\n\n",
                    new String(in.readNBytes(26), StandardCharsets.UTF_8));
            System.out.println("SSE first event ms=" + firstMillis + "; two heartbeats received before cancellation");
        } finally { in.close(); }
        assertTrue(CANCELLED.await(10, TimeUnit.SECONDS));
        assertEquals(before + 1, POSTS.get());
    }

    @Test
    void knowledgeAndAlertsUseSeparateCapacity() throws Exception {
        try {
            assertTrue(rules.install("read.qps=0.1\nmodel.qps=8\nalert.qps=1000"));
            assertEquals(429, send(request("/api/admin/knowledge/documents")
                    .header("Authorization", "Basic dGVzdDp0ZXN0")).statusCode());
            assertEquals(200, send(request("/api/admin/alerts")
                    .header("Authorization", "Basic dGVzdDp0ZXN0")).statusCode());
            assertTrue(rules.install("read.qps=1000\nmodel.qps=8\nalert.qps=0.1"));
            assertEquals(429, send(request("/api/admin/alerts")
                    .header("Authorization", "Basic dGVzdDp0ZXN0")).statusCode());
            assertEquals(200, send(request("/api/admin/knowledge/documents")
                    .header("Authorization", "Basic dGVzdDp0ZXN0")).statusCode());
        } finally {
            rules.restoreDefaults();
        }
    }

    @Test
    void droppedPostIsNeverReplayed() throws Exception {
        int before = POSTS.get();
        try {
            var response = send(request("/api/chat/drop").header("Cookie", "solace_session=test")
                    .header("X-Requested-With", "SolaceAI").POST(HttpRequest.BodyPublishers.noBody()));
            assertTrue(response.statusCode() >= 500);
        } catch (IOException expectedDisconnect) {
            // A connection closed before response headers may terminate the downstream connection.
        }
        assertEquals(before + 1, POSTS.get());
    }

    @AfterAll static void close() {
        CONSUL.stop(0);
        FIRST.stop(0);
        OTHER.stop(0);
    }
}
