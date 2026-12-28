package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.Message;
import com.sun.net.httpserver.HttpServer;
import tools.jackson.databind.json.JsonMapper;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.*;
import static org.junit.jupiter.api.Assertions.*;

class PythonModelGatewayTest {
    HttpServer server;
    PythonModelGateway gateway;
    AtomicReference<String> request=new AtomicReference<>(), reply=new AtomicReference<>(), type=new AtomicReference<>();
    @BeforeEach void start() throws Exception {
        server=HttpServer.create(new InetSocketAddress("127.0.0.1",0),0);
        server.createContext("/v1/chat/completions",x->{
            request.set(new String(x.getRequestBody().readAllBytes(),StandardCharsets.UTF_8));
            byte[] body=reply.get().getBytes(StandardCharsets.UTF_8);
            x.getResponseHeaders().set("Content-Type",type.get());
            x.sendResponseHeaders(200,body.length); x.getResponseBody().write(body); x.close();
        });
        server.start();
        gateway=new PythonModelGateway(JsonMapper.builder().build(),"http://127.0.0.1:"+server.getAddress().getPort(),"","","","");
    }
    @AfterEach void stop() { server.stop(0); }
    @Test void classifierAndStreamingAdapterIdentity() {
        type.set("application/json");
        reply.set("{\"model\":\"solace-emotion\",\"choices\":[{\"message\":{\"content\":\"焦虑\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}");
        var messages=List.of(new Message("user","测试"));
        var result=gateway.complete("local",false,"solace-emotion",messages);
        assertEquals("焦虑",result.text()); assertEquals(4,result.promptTokens());
        var json=JsonMapper.builder().build().readTree(request.get());
        assertFalse(json.path("stream").asBoolean()); assertEquals(16,json.path("max_tokens").asInt());
        type.set("text/event-stream");
        reply.set("data: {\"model\":\"solace-response\",\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n\n"
                +"data: {\"model\":\"solace-response\",\"choices\":[{\"delta\":{\"content\":\"呀\"}}]}\n\ndata: [DONE]\n\n");
        result=gateway.complete("local",false,"solace-response",messages);
        assertEquals("你好呀",result.text()); assertTrue(result.firstModelOutputMillis()>=0);
        assertTrue(JsonMapper.builder().build().readTree(request.get()).path("stream").asBoolean());
    }
    @Test void rejectsMismatchIncompleteAndUnauthorized() {
        var messages=List.of(new Message("user","测试"));
        type.set("application/json"); reply.set("{\"model\":\"wrong\",\"choices\":[]}");
        assertThrows(IllegalStateException.class,()->gateway.complete("local",false,"solace-emotion",messages));
        type.set("text/event-stream"); reply.set("data: {\"model\":\"solace-response\",\"choices\":[{\"delta\":{\"content\":\"未完成\"}}]}\n");
        assertThrows(IllegalStateException.class,()->gateway.complete("local",false,"solace-response",messages));
        reply.set("data: {\"choices\":[{\"delta\":{\"content\":\"无身份\"}}]}\n\ndata: [DONE]\n\n");
        assertThrows(IllegalStateException.class,()->gateway.complete("local",false,"solace-response",messages));
        assertThrows(SecurityException.class,()->gateway.complete("cloud",false,"solace-response",messages));
        assertThrows(IllegalArgumentException.class,()->PythonModelGateway.localEndpoint("http://localhost:1234"));
        assertThrows(IllegalArgumentException.class,()->PythonModelGateway.localEndpoint("http://127.0.0.1:1234@evil.test"));
    }
}
