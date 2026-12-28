package com.solaceai.identity;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import tools.jackson.databind.json.JsonMapper;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import static org.junit.jupiter.api.Assertions.*;

class LoopbackCodeDeliveryTest {
    private final String secret="synthetic-test-credential-1234567890";
    private final JsonMapper json=JsonMapper.builder().build();
    @Test void acceptsOnlyLiteralLoopbackAndStrongSecret() {
        assertThrows(IllegalArgumentException.class,()->new LoopbackCodeDelivery("http://localhost:1234/send",secret,json));
        assertThrows(IllegalArgumentException.class,()->new LoopbackCodeDelivery("https://127.0.0.1:1234/send",secret,json));
        assertThrows(IllegalArgumentException.class,()->new LoopbackCodeDelivery("http://127.0.0.1:1234/send","short",json));
    }
    @Test void postsSyntheticPayloadAndRejectsRedirects() throws Exception {
        var received=new AtomicReference<String>();
        var server=HttpServer.create(new InetSocketAddress("127.0.0.1",0),0);
        server.createContext("/send",exchange->{
            received.set(exchange.getRequestHeaders().getFirst("Authorization")+" "+new String(exchange.getRequestBody().readAllBytes(),StandardCharsets.UTF_8));
            exchange.sendResponseHeaders(204,-1);exchange.close();
        });
        server.createContext("/redirect",exchange->{
            exchange.getResponseHeaders().set("Location","/send");
            exchange.sendResponseHeaders(302,-1);exchange.close();
        });
        server.start();
        try {
            String base="http://127.0.0.1:"+server.getAddress().getPort();
            new LoopbackCodeDelivery(base+"/send",secret,json).deliver("synthetic@example.org","123456");
            assertTrue(received.get().contains("Bearer "+secret));
            assertTrue(received.get().contains("synthetic@example.org"));
            assertTrue(received.get().contains("123456"));
            received.set(null);
            assertThrows(IllegalStateException.class,()->new LoopbackCodeDelivery(base+"/redirect",secret,json).deliver("synthetic@example.org","123456"));
            assertNull(received.get());
        } finally { server.stop(0); }
    }
}
