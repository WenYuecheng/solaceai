package com.solaceai.gateway;

import com.sun.net.httpserver.HttpServer;
import java.net.*;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import org.junit.jupiter.api.*;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.*;
import static org.junit.jupiter.api.Assertions.*;

@ActiveProfiles("test")
@SpringBootTest(webEnvironment=SpringBootTest.WebEnvironment.RANDOM_PORT,properties={
    "solace.p3-enabled=true","solace.gateway.mode=multitenant","spring.cloud.config.enabled=false",
    "spring.cloud.consul.enabled=false","spring.cloud.consul.discovery.enabled=false",
    "spring.cloud.loadbalancer.cache.enabled=false","spring.cloud.nacos.discovery.enabled=false",
    "spring.cloud.nacos.config.enabled=false"})
class P3GatewayHttpTest {
    static final AtomicInteger CALLS=new AtomicInteger();
    static final AtomicReference<String> LAST=new AtomicReference<>();
    static final AtomicBoolean CLEAN=new AtomicBoolean();
    static final CountDownLatch RELEASE=new CountDownLatch(1);
    static final HttpServer UPSTREAM=start();
    static final HttpClient HTTP=HttpClient.newHttpClient();
    @LocalServerPort int port;
    static HttpServer start() {
        try {
            var s=HttpServer.create(new InetSocketAddress("127.0.0.1",0),0);
            s.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
            s.createContext("/",x->{
                CALLS.incrementAndGet(); LAST.set(x.getRequestURI().getPath());
                CLEAN.set(x.getRequestHeaders().getFirst("X-Solace-Internal-Secret")==null
                    && x.getRequestHeaders().getFirst("X-Tenant-Id")==null
                    && x.getRequestHeaders().getFirst("Authorization")==null
                    && "school-a".equals(x.getRequestHeaders().getFirst("X-Scope-Expected-Tenant")));
                if(x.getRequestURI().getPath().equals("/api/chat/stream")) {
                    x.getResponseHeaders().set("Content-Type","text/event-stream");
                    x.sendResponseHeaders(200,0);
                    try(var out=x.getResponseBody()) {
                        out.write("event: status\ndata: ready\n\n".getBytes(StandardCharsets.UTF_8));out.flush();
                        try { RELEASE.await(15,TimeUnit.SECONDS); } catch(InterruptedException e) { Thread.currentThread().interrupt(); }
                        out.write("event: done\ndata: ok\n\n".getBytes(StandardCharsets.UTF_8));
                    }
                } else {
                    byte[] body="{}".getBytes(StandardCharsets.UTF_8);
                    x.sendResponseHeaders(200,body.length);try(var out=x.getResponseBody()) { out.write(body); }
                }
            });
            s.start();return s;
        } catch(Exception e) { throw new ExceptionInInitializerError(e); }
    }
    @DynamicPropertySource static void properties(DynamicPropertyRegistry p) {
        String uri="http://127.0.0.1:"+UPSTREAM.getAddress().getPort();
        p.add("spring.cloud.discovery.client.simple.instances.solace-care[0].uri",()->uri);
        p.add("spring.cloud.discovery.client.simple.instances.solace-knowledge[0].uri",()->uri);
    }
    HttpRequest.Builder request(String path,boolean cookie,boolean tenant) {
        var b=HttpRequest.newBuilder(URI.create("http://127.0.0.1:"+port+path))
            .header("X-Solace-Internal-Secret","forged").header("X-Tenant-Id","other")
            .header("Authorization","Bearer forged");
        if(cookie) b.header("Cookie","solace_scope=valid");
        if(tenant) b.header("X-Scope-Expected-Tenant","school-a");
        return b;
    }
    @Test void restrictedRoutesAndHeaders() throws Exception {
        int before=CALLS.get();
        for(String path:new String[]{"/internal/knowledge/search","/api/admin/knowledge","/api/v2/knowledge/internal",
            "/api/sessions/abc/extra","/api/admin/cases/abc/private","/mcp","/api/unknown"}) {
            var r=HTTP.send(request(path,true,true).GET().build(),HttpResponse.BodyHandlers.ofString());
            assertTrue(r.statusCode()>=400,path);
        }
        assertEquals(before,CALLS.get());
        assertEquals(401,HTTP.send(request("/api/v2/knowledge/documents",false,true).GET().build(),HttpResponse.BodyHandlers.ofString()).statusCode());
        assertEquals(401,HTTP.send(request("/api/sessions",true,false).GET().build(),HttpResponse.BodyHandlers.ofString()).statusCode());
        var r=HTTP.send(request("/api/v2/knowledge/documents",true,true).GET().build(),HttpResponse.BodyHandlers.ofString());
        assertEquals(200,r.statusCode());assertEquals("no-store",r.headers().firstValue("Cache-Control").orElse(""));
        assertEquals("/api/v2/knowledge/documents",LAST.get());assertTrue(CLEAN.get());
        var bad=HTTP.send(request("/api/memories",true,true).header("Origin","https://evil.invalid")
            .POST(HttpRequest.BodyPublishers.ofString("{}")).build(),HttpResponse.BodyHandlers.ofString());
        assertEquals(403,bad.statusCode());
    }
    @Test void streamIsForwardedBeforeCompletion() throws Exception {
        String origin="http://127.0.0.1:"+port;
        try {
            long started=System.nanoTime();
            var r=HTTP.send(request("/api/chat/stream",true,true).header("Origin",origin)
                .POST(HttpRequest.BodyPublishers.ofString("{}")).build(),HttpResponse.BodyHandlers.ofInputStream());
            assertEquals(200,r.statusCode());
            assertEquals("no-store",r.headers().firstValue("Cache-Control").orElse(""));
            assertEquals("no",r.headers().firstValue("X-Accel-Buffering").orElse(""));
            try(var in=r.body()) {
                byte[] first=in.readNBytes("event: status\ndata: ready\n\n".length());
                assertEquals("event: status\ndata: ready\n\n",new String(first,StandardCharsets.UTF_8));
                assertTrue(System.nanoTime()-started<TimeUnit.SECONDS.toNanos(12),"First SSE event must arrive before upstream completion");
                RELEASE.countDown();
                assertTrue(new String(in.readAllBytes(),StandardCharsets.UTF_8).contains("event: done"));
            }
        } finally { RELEASE.countDown(); }
    }
    @AfterAll static void close() { RELEASE.countDown();UPSTREAM.stop(0); }
}
