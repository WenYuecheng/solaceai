package com.solaceai.notify;
import com.solaceai.notify.Contracts.*;
import org.junit.jupiter.api.*;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;
import java.util.concurrent.*;
import static org.assertj.core.api.Assertions.*;
import static org.mockito.Mockito.*;

@SpringBootTest(properties={"spring.profiles.active=test","spring.cloud.consul.enabled=false","spring.cloud.config.enabled=false",
    "spring.datasource.url=jdbc:h2:mem:notifytests;MODE=MySQL;DATABASE_TO_LOWER=TRUE;DB_CLOSE_DELAY=-1",
    "solace.p3-enabled=false","solace.p4-enabled=false"})
class NotifyTests {
    @Autowired NotifyStore store;
    @Autowired JdbcTemplate db;
    @Autowired tools.jackson.databind.ObjectMapper json;
    Event event(String tenant) { return new Event(tenant,UUID.randomUUID().toString(),"CARE_RISK_REGISTERED",1); }
    Risk risk(Event e,String... people) { return new Risk(e.tenant(),e.eventId(),List.of(people)); }
    String task(Event e) { return (String)store.tasks(e.tenant(),false).stream().filter(m->e.eventId().equals(m.get("eventId"))).findFirst().orElseThrow().get("id"); }

    @Test void duplicateAndCrossTenantAreRejected() {
        var e=event("schoolA");
        assertThatThrownBy(()->store.accept(e,new Risk("schoolB",e.eventId(),List.of("member")))).isInstanceOf(IllegalArgumentException.class);
        store.accept(e,risk(e,"member","member"));
        store.accept(e,risk(e,"newDuty"));
        assertThat(store.tasks("schoolA",false)).filteredOn(m->e.eventId().equals(m.get("eventId"))).hasSize(1);
        assertThat(store.tasks("schoolB",false)).isEmpty();
    }
    @Test void concurrentClaimsAndManualResolution() throws Exception {
        var e=event("race");store.accept(e,risk(e,"member"));String id=task(e);
        var pool=Executors.newFixedThreadPool(8);
        try {
            var work=new ArrayList<Future<String>>();
            for(int i=0;i<8;i++) work.add(pool.submit(()->store.claim(id)));
            String owner=null;int wins=0;
            for(var f:work) { String value=f.get();if(value!=null){owner=value;wins++;} }
            assertThat(wins).isEqualTo(1);
            store.finish(id,owner,"UNKNOWN");
            var resolutions=new ArrayList<Future<Boolean>>();
            for(int i=0;i<8;i++) resolutions.add(pool.submit(()->{
                try { store.resolve("race",id,"admin","RETRY","ticket_123");return true; }
                catch(ResponseStatusException conflict){return false;}
            }));
            int resolved=0;for(var f:resolutions) if(f.get()) resolved++;
            assertThat(resolved).isEqualTo(1);
            assertThat(db.queryForObject("select count(*) from notify_audit where task_id=? and action='MANUAL_RETRY'",Integer.class,id)).isEqualTo(1);
        } finally { pool.shutdownNow(); }
    }
    @Test void logOnlyCannotBeMarkedDeliveredAndUnknownExpiresWithoutRetry() {
        var e=event("states");store.accept(e,risk(e,"member"));String id=task(e);
        String owner=store.claim(id);store.finish(id,owner,"LOG_ONLY");
        assertThatThrownBy(()->store.resolve("states",id,"admin","DELIVERED","ticket_123")).isInstanceOf(ResponseStatusException.class);
        store.resolve("states",id,"admin","RETRY","ticket_123");
        store.claim(id);
        db.update("update notify_task set lease_until=0 where id=?",id);store.expire();
        assertThat(store.claim(id)).isNull();
        assertThat(store.tasks("states",false)).singleElement().extracting(m->m.get("state")).isEqualTo("UNKNOWN");
    }
    @Test void deadRecoveryRequiresMatchingTenantAndIsSingleUse() {
        var e=event("dead");store.dead(e,"NO_DUTY");
        String id=(String)store.deadLetters("dead").getFirst().get("id");
        assertThatThrownBy(()->store.deadEvent("other",id)).isInstanceOf(ResponseStatusException.class);
        store.recoverDead("dead",id,"admin",e,risk(e,"member"));
        assertThatThrownBy(()->store.recoverDead("dead",id,"admin",e,risk(e,"member"))).isInstanceOf(ResponseStatusException.class);
        assertThat(store.deadLetters("dead")).isEmpty();
    }
    @Test void migrationDoesNotOverwriteAndValidationRetriesAreBounded() {
        var row=new HistoryImport.Row("history","evt","member","UNKNOWN");store.importRow(row);store.importRow(row);
        assertThatThrownBy(()->store.importRow(new HistoryImport.Row("history","evt","member","PENDING"))).isInstanceOf(ResponseStatusException.class);
        var e=event("retry");store.accept(e,risk(e,"member"));String id=task(e);
        for(int i=0;i<3;i++) store.validationFailed(id,store.claim(id));
        assertThat(store.claim(id)).isNull();
        assertThat(store.tasks("retry",false)).singleElement().extracting(m->m.get("state")).isEqualTo("DEAD");
    }

    @Test void loopbackDeliveryAndUncertainResponseNeverResend() throws Exception {
        var server=com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1",0),0);
        var calls=new java.util.concurrent.atomic.AtomicInteger();
        var status=new java.util.concurrent.atomic.AtomicInteger(200);
        server.createContext("/sink",exchange->{
            calls.incrementAndGet();exchange.getRequestBody().readAllBytes();
            exchange.sendResponseHeaders(status.get(),-1);exchange.close();
        });
        server.start();
        try {
            var care=mock(CareClient.class);
            var e=event("sink");store.accept(e,risk(e,"member"));String id=task(e);
            when(care.risk(any())).thenReturn(risk(e,"member"));
            var dispatch=new Dispatch(store,care,"loopback","http://127.0.0.1:"+server.getAddress().getPort()+"/sink");
            dispatch.deliver(id,e.tenant(),e.eventId(),"member");
            dispatch.deliver(id,e.tenant(),e.eventId(),"member");
            assertThat(calls.get()).isEqualTo(1);
            assertThat(store.tasks("sink",false)).singleElement().extracting(m->m.get("state")).isEqualTo("DELIVERED");
            var e2=event("uncertain");store.accept(e2,risk(e2,"member"));String id2=task(e2);
            when(care.risk(any())).thenReturn(risk(e2,"member"));status.set(500);
            dispatch.deliver(id2,e2.tenant(),e2.eventId(),"member");
            dispatch.deliver(id2,e2.tenant(),e2.eventId(),"member");
            assertThat(calls.get()).isEqualTo(2);
            assertThat(store.tasks("uncertain",false)).singleElement().extracting(m->m.get("state")).isEqualTo("UNKNOWN");
        } finally { server.stop(0); }
    }
    @Test void revokedDutyIsSuppressedAndNewDutyCanBeDispatched() {
        var e=event("revoked");store.accept(e,risk(e,"old"));String id=task(e);
        var care=mock(CareClient.class);when(care.risk(any())).thenReturn(risk(e,"new"));
        var dispatch=new Dispatch(store,care,"log","");
        dispatch.deliver(id,e.tenant(),e.eventId(),"old");
        assertThat(store.tasks("revoked",false)).extracting(m->m.get("state")).containsExactlyInAnyOrder("SUPPRESSED","PENDING");
    }

    @Test void restoredDutyReactivatesSuppressedTaskWithoutDuplicating() {
        var e=event("restored");store.accept(e,risk(e,"member"));String id=task(e);
        store.finish(id,store.claim(id),"SUPPRESSED");
        store.reconcileDuty(e,risk(e,"member"));
        assertThat(store.tasks("restored",false)).singleElement().extracting(m->m.get("state")).isEqualTo("SUPPRESSED");
        store.dead(e,"NO_DUTY");
        String dead=(String)store.deadLetters("restored").getFirst().get("id");
        store.recoverDead("restored",dead,"admin",e,risk(e,"member"));
        assertThat(store.tasks("restored",false)).singleElement().extracting(m->m.get("state")).isEqualTo("PENDING");
    }
    @Test void diagnosticsOnlySendSyntheticDataToControlledLoopback() throws Exception {
        var server=com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1",0),0);
        var bodies=new CopyOnWriteArrayList<String>();
        var code=new java.util.concurrent.atomic.AtomicInteger(200);
        server.createContext("/sink",exchange->{
            bodies.add(new String(exchange.getRequestBody().readAllBytes(),java.nio.charset.StandardCharsets.UTF_8));
            exchange.getResponseHeaders().set("Location","http://example.com/");
            exchange.sendResponseHeaders(code.get(),-1);exchange.close();
        });
        server.start();
        try {
            String address="http://127.0.0.1:"+server.getAddress().getPort()+"/sink";
            var diagnostics=new DeliveryDiagnostics(store,json,"loopback","notify",address);
            assertThat(diagnostics.status()).containsEntry("testAvailable",true).doesNotContainKey("sink");
            var result=diagnostics.test("school-probe","admin");
            assertThat(result).containsEntry("status","LOOPBACK_ACCEPTED");
            assertThat(bodies).hasSize(1);
            assertThat(bodies.getFirst()).contains("synthetic","Synthetic notification test").doesNotContain("school-probe","admin");
            assertThat(db.queryForObject("select count(*) from notify_probe where tenant=? and state='LOOPBACK_ACCEPTED'",Integer.class,"school-probe")).isEqualTo(1);
            code.set(302);
            assertThatThrownBy(()->diagnostics.test("school-probe","admin")).isInstanceOf(ResponseStatusException.class);
            assertThat(bodies).hasSize(2);
            assertThat(db.queryForObject("select count(*) from notify_probe where tenant=? and state='UNKNOWN'",Integer.class,"school-probe")).isEqualTo(1);
            assertThatThrownBy(()->new DeliveryDiagnostics(store,json,"log","notify",address).test("school-probe","admin"))
                .isInstanceOf(ResponseStatusException.class);
            assertThatThrownBy(()->new DeliveryDiagnostics(store,json,"loopback","migration",address).test("school-probe","admin"))
                .isInstanceOf(ResponseStatusException.class);
            for(String url:List.of("http://example.com:80/sink","http://localhost:80/sink","http://127.0.0.1:80/sink?to=x",
                "http://user@127.0.0.1:80/sink","https://127.0.0.1:80/sink","http://127.0.0.1:80/sink#x"))
                assertThat(DeliveryDiagnostics.controlledSink(url)).isNull();
        } finally { server.stop(0); }
    }
    @Test void diagnosticsRequireWholeSchoolAdminAndRejectRecipientOverrides() {
        var identity=mock(NotifyIdentity.class);
        var diagnostics=new DeliveryDiagnostics(store,json,"log","disabled","");
        var controller=new NotifyAdmin(identity,store,mock(CareClient.class),diagnostics);
        var request=new org.springframework.mock.web.MockHttpServletRequest("POST","/api/v2/notifications/test");
        var scoped=new com.solaceai.api.identity.IdentityContracts.Session("account","school","admin",
            List.of(new com.solaceai.api.identity.ResourcePolicy.Grant("SCHOOL_ADMIN","campus",null,null)),List.of("school"));
        when(identity.verify(request)).thenReturn(scoped);
        assertThatThrownBy(()->controller.status(request)).isInstanceOf(ResponseStatusException.class);
        assertThatThrownBy(()->controller.test(request,null)).isInstanceOf(ResponseStatusException.class);
        var school=new com.solaceai.api.identity.IdentityContracts.Session("account","school","admin",
            List.of(new com.solaceai.api.identity.ResourcePolicy.Grant("SCHOOL_ADMIN",null,null,null)),List.of("school"));
        when(identity.verify(request)).thenReturn(school);
        assertThat(controller.status(request)).containsEntry("testAvailable",false);
        assertThatThrownBy(()->controller.test(request,Map.of("recipient","someone"))).isInstanceOf(ResponseStatusException.class);
        request.addParameter("recipient","someone");
        assertThatThrownBy(()->controller.test(request,null)).isInstanceOf(ResponseStatusException.class);
    }
}
