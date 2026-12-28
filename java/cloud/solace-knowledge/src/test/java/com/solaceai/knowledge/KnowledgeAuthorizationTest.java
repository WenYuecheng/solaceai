package com.solaceai.knowledge;

import com.sun.net.httpserver.HttpServer;
import com.solaceai.api.knowledge.KnowledgeContracts.*;
import org.junit.jupiter.api.*;
import org.springframework.web.server.ResponseStatusException;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class KnowledgeAuthorizationTest {
    HttpServer identity;
    AtomicReference<String> response=new AtomicReference<>();
    KnowledgeStore store;
    KnowledgeController controller;
    @BeforeEach void setup() throws Exception {
        identity=HttpServer.create(new InetSocketAddress("127.0.0.1",0),0);
        identity.createContext("/internal/session/verify",exchange->{
            if(!"secret".equals(exchange.getRequestHeaders().getFirst("X-Solace-Internal-Secret"))
                || !"a".equals(exchange.getRequestHeaders().getFirst("X-Scope-Expected-Tenant"))) {
                exchange.sendResponseHeaders(403,-1);exchange.close();return;
            }
            byte[] body=response.get().getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type","application/json");
            exchange.sendResponseHeaders(200,body.length);exchange.getResponseBody().write(body);exchange.close();
        });
        identity.start();
        store=mock(KnowledgeStore.class);
        controller=new KnowledgeController(store,null,"http://127.0.0.1:"+identity.getAddress().getPort(),"secret","http://localhost:5173");
    }
    @AfterEach void close() { identity.stop(0); }
    String session(String role,String campus) {
        return "{\"accountId\":\"account\",\"tenantId\":\"a\",\"memberId\":\"member\",\"roles\":[{\"role\":\""+role+"\",\"campusId\":"+campus+",\"departmentId\":null,\"assigneeId\":null}],\"tenants\":[\"a\"]}";
    }
    @Test void internalSecretAndTenantVerification() {
        assertThrows(ResponseStatusException.class,()->controller.search("wrong",new Search("a","q",1)));
        response.set(session("SCHOOL_ADMIN","null"));
        assertThrows(ResponseStatusException.class,()->controller.documents("cookie","b"));
        assertThrows(ResponseStatusException.class,()->controller.ingest("cookie","a","https://evil.example",new Ingest(null,"s","text")));
        verifyNoInteractions(store);
        when(store.documents("a")).thenReturn(List.of());
        assertEquals(List.of(),controller.documents("cookie","a"));
    }
    @Test void studentCanSearchButCannotManageAndScopedAdminCannotManageSchool() {
        response.set(session("STUDENT","null"));
        var expected=new SearchResult(List.of(),Map.of());
        when(store.search(new Search("a","q",1),false)).thenReturn(expected);
        assertEquals(expected,controller.searchUser("cookie","a",new Search("b","q",1)));
        assertThrows(ResponseStatusException.class,()->controller.documents("cookie","a"));
        response.set(session("SCHOOL_ADMIN","\"campus\""));
        assertThrows(ResponseStatusException.class,()->controller.documents("cookie","a"));
    }
    @Test void remoteComputeAddressesRejected() {
        assertThrows(IllegalArgumentException.class,()->LocalCompute.client("https://example.com"));
        assertThrows(IllegalArgumentException.class,()->LocalCompute.client("http://127.0.0.1.evil.example"));
    }
    @Test void backupRequiresSchoolAdminAndRestoreRequiresUntamperedSchoolSignature() {
        String origin="http://localhost:5173";
        var doc=new KnowledgeStore.BackupDocument("doc","source","内容",KnowledgeStore.digest("内容"));
        var raw=new KnowledgeStore.Backup("solace-knowledge-active-v1","a",List.of(doc),null);
        response.set(session("STUDENT","null"));
        assertThrows(ResponseStatusException.class,()->controller.backup("cookie","a",origin));
        response.set(session("SCHOOL_ADMIN","null"));
        when(store.backup("a")).thenReturn(raw);
        var signed=controller.backup("cookie","a",origin);
        assertNotNull(signed.signature());
        assertThrows(ResponseStatusException.class,()->controller.restore("cookie","a","https://evil.example",signed));
        var tampered=new KnowledgeStore.Backup(signed.format(),"a",List.of(
            new KnowledgeStore.BackupDocument("doc","source","篡改",doc.digest())),signed.signature());
        assertThrows(ResponseStatusException.class,()->controller.restore("cookie","a",origin,tampered));
        var foreign=new KnowledgeStore.Backup(signed.format(),"b",signed.documents(),signed.signature());
        assertThrows(ResponseStatusException.class,()->controller.restore("cookie","a",origin,foreign));
        when(store.restore("a",signed)).thenReturn(Map.of("restoredDocuments",1));
        assertEquals(1,controller.restore("cookie","a",origin,signed).get("restoredDocuments"));
    }
}
