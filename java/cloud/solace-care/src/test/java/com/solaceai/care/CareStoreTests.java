package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.api.identity.ResourcePolicy.Grant;
import com.solaceai.care.AgentPort.*;
import org.junit.jupiter.api.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.support.JdbcTransactionManager;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;
import static org.junit.jupiter.api.Assertions.*;

class CareStoreTests {
    JdbcTemplate db;
    DriverManagerDataSource source;
    CareStore a,b;
    AtomicLong time=new AtomicLong(1_000_000);
    Session student(String tenant,String member) {
        return new Session("account",tenant,member,List.of(new Grant("STUDENT","campus","dept",null)),List.of(tenant));
    }
    Result result() { return new Result("synthetic answer",List.of(new Evidence("1","title","synthetic evidence")),"report","summary"); }
    @BeforeEach void setup() throws Exception {
        source=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";MODE=MySQL;DATABASE_TO_LOWER=TRUE;DB_CLOSE_DELAY=-1","sa","");
        db=new JdbcTemplate(source);
        new CareMigrations(source,db).afterPropertiesSet();
        var mapper=JsonMapper.builder().build();
        a=new CareStore(db,new JdbcTransactionManager(source),mapper,time::get);
        var second=new DriverManagerDataSource(source.getUrl(),"sa","");
        b=new CareStore(new JdbcTemplate(second),new JdbcTransactionManager(second),mapper,time::get);
    }
    @Test void summaryCoverageUsesCompletedOrderAndOnlyAdvancesAtomically() {
        var s=student("school","m");
        var old=a.begin(s,null,"old","late","local",false);
        a.abandon(old);
        for(int n=0;n<8;n++) {
            var claim=a.begin(s,old.session(),"run"+n,"turn"+n,"local",false);
            a.complete(claim,new Result("answer",List.of(),"",""));
        }
        var retry=b.begin(s,old.session(),"old","late","local",false);
        assertEquals(16,retry.input().history().size());
        assertThrows(IllegalArgumentException.class,()->b.complete(retry,new Result("answer",List.of(),"","bad",3)));
        assertThrows(IllegalArgumentException.class,()->b.complete(retry,new Result("answer",List.of(),"","",12)));
        b.complete(retry,new Result("answer",List.of(),"","first six",12));
        var next=a.begin(s,old.session(),"next","now","local",false);
        assertEquals("first six",next.input().summary());
        assertEquals(6,next.input().history().size());
        assertEquals("turn6",next.input().history().getFirst().content());
        assertEquals("late",next.input().history().get(4).content());
        a.complete(next,new Result("answer",List.of(),"",""));
        var after=b.begin(s,old.session(),"last","again","local",false);
        assertEquals("first six",after.input().summary());
        assertEquals(8,after.input().history().size());
    }

    @Test void publicationRecoveryAndSyntheticExportFailClosed() {
        var identity=org.mockito.Mockito.mock(CareIdentity.class);
        var req=new org.springframework.mock.web.MockHttpServletRequest();
        var api=new CareInsights(identity,a,db,"");
        var eval=new CareEvaluation(identity,a,db,JsonMapper.builder().build(),"school","fixture");
        var disabled=new CareEvaluation(identity,a,db,JsonMapper.builder().build(),"","");
        var c=a.begin(student("school","fixture"),null,"run","fixture input","local",false);
        a.risk(c,"rule");
        a.complete(c,result());
        var other=a.begin(student("school","other"),null,"run","unrelated","local",false);
        a.complete(other,result());
        var grant=new Grant("SCHOOL_ADMIN",null,null,null);
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","school","admin",List.of(grant),List.of("school")));
        assertThrows(ResponseStatusException.class,()->disabled.export(req,"run"));
        assertEquals("fixture input",eval.export(req,"run").get("user_input"));
        assertEquals(List.of("synthetic evidence"),eval.export(req,"run").get("retrieved_contexts"));
        String event=(String)api.jobs(req).getFirst().get("event_id");
        var confirm=new CareInsights.Recovery(true,3);
        assertThrows(ResponseStatusException.class,()->api.recover(req,event,confirm));
        db.update("update care_outbox set state='PUBLISHING',lease_version=3,lease_until=?",Long.MAX_VALUE);
        assertThrows(ResponseStatusException.class,()->api.recover(req,event,confirm));
        db.update("update care_outbox set lease_until=0");
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","elsewhere","admin",List.of(grant),List.of("elsewhere")));
        assertThrows(ResponseStatusException.class,()->api.recover(req,event,confirm));
        assertThrows(ResponseStatusException.class,()->eval.export(req,"run"));
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","school","admin",List.of(grant),List.of("school")));
        assertThrows(ResponseStatusException.class,()->api.recover(req,event,new CareInsights.Recovery(true,2)));
        assertTrue(api.recover(req,event,confirm).get("requeued"));
        assertThrows(ResponseStatusException.class,()->api.recover(req,event,confirm));
        a.hide("school","fixture",c.session());
        assertThrows(ResponseStatusException.class,()->eval.export(req,"run"));
    }

    @Test void sanitizedTraceAndExportIsolation() {
        var identity=org.mockito.Mockito.mock(CareIdentity.class);
        var req=new org.springframework.mock.web.MockHttpServletRequest();
        var api=new CareInsights(identity,a,db,"");
        var trace=new RunTrace();
        trace.capture(Map.of("node","search_memory","status","completed","secret","sensitive"));
        trace.capture(Map.of("node","sensitive","status","completed"));
        trace.capture(Map.of("node","review","status","sensitive"));
        var c=a.begin(student("school","member"),null,"run","sensitive","local",false);
        a.complete(c,result(),trace);
        var grant=new Grant("SCHOOL_ADMIN",null,null,null);
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(student("school","member"));
        assertEquals(List.of("local"),api.status(req).get("availableChatBackends"));
        assertThrows(ResponseStatusException.class,()->api.traces(req));
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","school","admin",
                List.of(new Grant("SCHOOL_ADMIN","campus",null,null)),List.of("school")));
        assertThrows(ResponseStatusException.class,()->api.reports(req));
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","school","admin",List.of(grant),List.of("school")));
        String id=(String)api.traces(req).getFirst().get("trace_id");
        assertEquals(2,api.trace(req,id).size());
        assertFalse(api.trace(req,id).toString().contains("sensitive"));
        assertEquals(1,api.tools(req).size());
        assertTrue(api.export(req).getBody().contains("local,1,1"));
        assertEquals(1,api.exports(req).size());
        org.mockito.Mockito.when(identity.verify(req)).thenReturn(new Session("a","other","admin",List.of(grant),List.of("other")));
        assertTrue(api.tools(req).isEmpty());
        assertThrows(ResponseStatusException.class,()->api.trace(req,id));
        a.hide("school","member",c.session());
        assertEquals(0,db.queryForObject("select count(*) from care_trace_step",Integer.class));
        assertEquals(0,db.queryForObject("select count(*) from care_run_trace",Integer.class));
    }

    @Test void onlyActiveAssignedCounselorSeesRiskRunMetadata() {
        var c=a.begin(student("school","member"),null,"run","sensitive","local",false);
        a.risk(c,"rule");a.complete(c,result(),new RunTrace());
        var records=new CareRecords(db,a,new JdbcTransactionManager(source));
        var admin=new Session("a","school","admin",List.of(new Grant("SCHOOL_ADMIN","campus","dept",null)),List.of("school"));
        var counselor=new com.solaceai.api.identity.IdentityContracts.Member("c","a","n","campus","dept",
            List.of(new Grant("COUNSELOR","campus","dept","c")));
        var worker=new Session("a","school","c",counselor.roles(),List.of("school"));
        String id=db.queryForObject("select case_id from care_case",String.class);
        records.assign(admin,id,counselor);
        assertThrows(ResponseStatusException.class,()->records.conversation(worker,c.session(),false));
        records.apply(worker,id,"acknowledge","");
        assertThrows(ResponseStatusException.class,()->records.conversation(admin,c.session(),false));
        assertEquals(Set.of("run_id","created_at"),records.conversation(worker,c.session(),false).getFirst().keySet());
        assertEquals(Set.of("trace_id","created_at"),records.conversation(worker,c.session(),true).getFirst().keySet());
        records.apply(worker,id,"close","done");
        assertThrows(ResponseStatusException.class,()->records.conversation(worker,c.session(),true));
    }

    @Test void migrationRestartAndChecksum() throws Exception {
        new CareMigrations(source,db).afterPropertiesSet();
        assertEquals(3,db.queryForObject("select count(*) from care_schema_history",Integer.class));
        for(int version:new int[]{1,2,3}) {
            String checksum=db.queryForObject("select checksum from care_schema_history where version_number=?",String.class,version);
            assertNotNull(checksum);
            db.update("update care_schema_history set checksum='invalid' where version_number=?",version);
            assertThrows(IllegalStateException.class,()->new CareMigrations(source,db).afterPropertiesSet());
            db.update("update care_schema_history set checksum=? where version_number=?",checksum,version);
        }
    }
    @Test void replayChecksInputModelSessionAndTenant() {
        var s=student("school-a","member");
        var c=a.begin(s,null,"run","hello","local",false);
        a.complete(c,result());
        assertEquals("synthetic answer",b.begin(s,null,"run","hello","local",false).replay().answer());
        assertThrows(ResponseStatusException.class,()->b.begin(s,null,"run","changed","local",false));
        assertThrows(ResponseStatusException.class,()->b.begin(s,null,"run","hello","cloud",true));
        assertThrows(ResponseStatusException.class,()->b.begin(s,"other","run","hello","local",false));
        var other=b.begin(student("school-b","member"),null,"run","hello","local",false);
        assertNull(other.replay());
        assertThrows(ResponseStatusException.class,()->b.messages("school-b","member",c.session()));
        assertThrows(ResponseStatusException.class,()->b.evidence("school-a","other","run","1"));
        assertEquals("title",a.evidence("school-a","member","run","1").get("title"));
    }
    @Test void expiredOwnerCannotWriteAfterTakeover() {
        var s=student("school","member");
        var old=a.begin(s,null,"run","hello","local",false);
        time.addAndGet(180001);
        var replacement=b.begin(s,old.session(),"run","hello","local",false);
        assertTrue(replacement.version()>old.version());
        assertFalse(a.renew(old));
        assertThrows(ResponseStatusException.class,()->a.complete(old,result()));
        a.abandon(old);
        b.complete(replacement,result());
        assertNotNull(a.begin(s,old.session(),"run","hello","local",false).replay());
    }
    @Test void concurrentSameTurnOnlyOneOwner() throws Exception {
        var gate=new CountDownLatch(1);
        try(var pool=Executors.newFixedThreadPool(2)) {
            Callable<Boolean> first=()->{gate.await();try {a.begin(student("school","member"),null,"run","hello","local",false);return true;} catch(ResponseStatusException e){assertEquals(409,e.getStatusCode().value());return false;}};
            Callable<Boolean> second=()->{gate.await();try {b.begin(student("school","member"),null,"run","hello","local",false);return true;} catch(ResponseStatusException e){assertEquals(409,e.getStatusCode().value());return false;}};
            var x=pool.submit(first);var y=pool.submit(second);gate.countDown();
            assertNotEquals(x.get(),y.get());
        }
        assertEquals(1,db.queryForObject("select count(*) from care_turn",Integer.class));
    }
    @Test void riskSurvivesAbandonAndDeduplicatesAndRecoversCase() {
        var c=a.begin(student("school","member"),null,"run","hello","local",false);
        a.risk(c,"rule");b.risk(c,"classification");a.abandon(c);
        assertEquals(1,db.queryForObject("select count(*) from care_risk",Integer.class));
        assertEquals(1,db.queryForObject("select count(*) from care_outbox",Integer.class));
        b.recoverCases();a.recoverCases();
        assertEquals(1,db.queryForObject("select count(*) from care_case",Integer.class));
        var retry=b.begin(student("school","member"),c.session(),"run","hello","local",false);
        b.complete(retry,result());
        assertEquals(1,db.queryForObject("select count(*) from care_case",Integer.class));
    }
    @Test void terminalFailureRollsBackButRiskRemains() {
        var c=a.begin(student("school","member"),null,"run","hello","local",false);
        a.risk(c,"rule");
        db.execute("alter table care_case add constraint reject_case check (state='IMPOSSIBLE')");
        assertThrows(RuntimeException.class,()->a.complete(c,result()));
        assertEquals("RUNNING",db.queryForObject("select state from care_turn",String.class));
        assertEquals(1,db.queryForObject("select count(*) from care_outbox",Integer.class));
        a.abandon(c);
        db.execute("alter table care_case drop constraint reject_case");
        b.recoverCases();
        assertEquals(1,db.queryForObject("select count(*) from care_case",Integer.class));
    }
    @Test void memoryDeleteInvalidatesActiveLeaseAndSummaryAndHideErasesSnapshots() {
        var s=student("school","member");var c=a.begin(s,null,"run","hello","local",false);
        db.update("insert into care_memory values(?,?,?,?,?)","school","member",1L,"preference",time.get());
        assertThrows(ResponseStatusException.class,()->a.deleteMemory("other","member",1));
        a.deleteMemory("school","member",1);
        assertThrows(ResponseStatusException.class,()->a.complete(c,result()));
        var retry=b.begin(s,c.session(),"run","hello","local",false);
        b.complete(retry,result());b.hide("school","member",c.session());
        assertTrue(a.export("school","member").isEmpty());
        assertThrows(ResponseStatusException.class,()->a.evidence("school","member","run","1"));
    }
    @Test void explicitMemoryReportAndFeedbackAreScoped() {
        var s=student("school","member");
        var c=a.begin(s,null,"run","请记住：我喜欢简短回答","local",false);
        a.complete(c,result());
        var memories=b.memories("school","member");
        assertEquals(1,memories.size());
        long id=((Number)memories.getFirst().get("id")).longValue();
        assertTrue(id<=9007199254740991L);
        assertTrue(b.memories("other","member").isEmpty());
        assertEquals("report",a.generateReport("school","member","run").get("report"));
        assertThrows(ResponseStatusException.class,()->a.generateReport("other","member","run"));
        a.feedback("school","member","run","helpful");
        assertThrows(ResponseStatusException.class,()->a.feedback("other","member","run","helpful"));
        b.deleteMemory("school","member",id);
        assertTrue(a.memories("school","member").isEmpty());
    }
    @Test void outboxRequiresSecretAndPublishesOnlyWithLease() {
        var c=a.begin(student("school","member"),null,"run","hello","local",false);
        a.risk(c,"rule");
        var outbox=new CareOutbox(db,new JdbcTransactionManager(source),"synthetic-secret");
        assertThrows(ResponseStatusException.class,()->outbox.claim("wrong"));
        var claim=outbox.claim("synthetic-secret");
        var receipt=(CareOutbox.Receipt)claim.get("receipt");
        assertNotNull(receipt);
        assertEquals(false,outbox.claim("synthetic-secret").get("available"));
        assertThrows(ResponseStatusException.class,()->outbox.confirm("synthetic-secret",
            new CareOutbox.Receipt(receipt.eventId(),receipt.owner(),receipt.version()+1)));
        outbox.confirm("synthetic-secret",receipt);
        assertEquals("PUBLISHED",db.queryForObject("select state from care_outbox",String.class));
        assertThrows(ResponseStatusException.class,()->outbox.confirm("synthetic-secret",receipt));
    }
    @Test void sessionCasesLinkOnceAndClosedCasesStayClosed() {
        var student=student("school","member");
        var first=a.begin(student,null,"run1","first","local",false);
        a.risk(first,"rule");a.complete(first,result());
        String caseId=db.queryForObject("select case_id from care_case",String.class);
        var second=b.begin(student,first.session(),"run2","second","local",false);
        b.risk(second,"selector");b.complete(second,result());
        assertEquals(1,db.queryForObject("select count(*) from care_case",Integer.class));
        assertEquals(2,db.queryForObject("select count(*) from care_case_event where case_id=?",Integer.class,caseId));
        db.update("update care_case set state='CLOSED' where case_id=?",caseId);
        a.recoverCases();b.recoverCases();
        assertEquals("CLOSED",db.queryForObject("select state from care_case where case_id=?",String.class,caseId));
        var third=a.begin(student,first.session(),"run3","third","local",false);
        a.risk(third,"classifier");a.complete(third,result());
        assertEquals(2,db.queryForObject("select count(*) from care_case",Integer.class));
        assertEquals(2,db.queryForObject("select count(*) from care_case_event where case_id=?",Integer.class,caseId));
        assertEquals("report",a.generateReport("school","member","run1").get("report"));
        assertEquals(caseId,db.queryForObject("select case_id from care_case_event where run_id='run1'",String.class));
    }
    @Test void legacyCaseLinksLazilyWithoutChangingClosedOrAssignedState() {
        var s=student("school","member");
        var first=a.begin(s,null,"run1","first","local",false);
        a.risk(first,"rule");a.complete(first,result());
        String caseId=db.queryForObject("select case_id from care_case",String.class);
        db.update("delete from care_case_event");db.update("delete from care_case_session");
        db.update("update care_case set state='ACKNOWLEDGED',assignee='counselor'");
        var second=b.begin(s,first.session(),"run2","second","local",false);
        b.risk(second,"selector");b.complete(second,result());
        assertEquals(1,db.queryForObject("select count(*) from care_case",Integer.class));
        assertEquals(2,db.queryForObject("select count(*) from care_case_event where case_id=?",Integer.class,caseId));
        assertEquals("ACKNOWLEDGED",db.queryForObject("select state from care_case",String.class));
    }
    @Test void interruptedUnknownRequiresReviewAndNeverCreatesRisk() {
        var c=a.begin(student("school","member"),null,"run","hello","local",false);
        a.reviewInterrupted();
        assertEquals(0,db.queryForObject("select count(*) from care_recovery_review",Integer.class));
        time.addAndGet(180001);b.reviewInterrupted();a.reviewInterrupted();
        assertEquals("REVIEW",db.queryForObject("select state from care_recovery_review",String.class));
        assertEquals(0,db.queryForObject("select count(*) from care_risk",Integer.class));
        a.risk(c,"rule");
        assertEquals("RESOLVED",db.queryForObject("select state from care_recovery_review",String.class));
        assertEquals(1,db.queryForObject("select count(*) from care_outbox",Integer.class));
    }
    @Test void concurrentRecoveryAndAssignmentPermissions() throws Exception {
        var c=a.begin(student("school","member"),null,"run","hello","local",false);
        a.risk(c,"rule");a.abandon(c);
        try(var pool=Executors.newFixedThreadPool(2)) {
            var x=pool.submit(a::recoverCases);var y=pool.submit(b::recoverCases);x.get();y.get();
        }
        String id=db.queryForObject("select case_id from care_case",String.class);
        var records=new CareRecords(db,a,new JdbcTransactionManager(source));
        var admin=new Session("a","school","admin",List.of(new Grant("SCHOOL_ADMIN","campus","dept",null)),List.of("school"));
        var counselor=new com.solaceai.api.identity.IdentityContracts.Member("c","a","n","campus","dept",
            List.of(new Grant("COUNSELOR","campus","dept","c")));
        var wrong=new com.solaceai.api.identity.IdentityContracts.Member("x","a","n","other","dept",
            List.of(new Grant("COUNSELOR","other","dept","x")));
        assertThrows(ResponseStatusException.class,()->records.assign(admin,id,wrong));
        records.assign(admin,id,counselor);
        var worker=new Session("a","school","c",counselor.roles(),List.of("school"));
        assertEquals(1,records.list(worker).size());
        assertTrue(records.list(admin).isEmpty());
        records.apply(worker,id,"acknowledge","");
        records.apply(worker,id,"notes","synthetic follow-up");
        records.apply(worker,id,"close","reason");
        assertThrows(ResponseStatusException.class,()->records.apply(worker,id,"acknowledge",""));
        assertThrows(ResponseStatusException.class,()->records.notes(student("other","c"),id));
    }

    @Test void advisorCannotReadCounselorNotesOrClose() {
        var c=a.begin(student("school","student"),null,"run","hello","local",false);
        a.risk(c,"rule");a.complete(c,result());
        String id=db.queryForObject("select case_id from care_case",String.class);
        var records=new CareRecords(db,a,new JdbcTransactionManager(source));
        var admin=new Session("a","school","admin",List.of(new Grant("SCHOOL_ADMIN","campus","dept",null)),List.of("school"));
        var target=new com.solaceai.api.identity.IdentityContracts.Member("advisor","a","n","campus","dept",
            List.of(new Grant("ADVISOR","campus","dept","advisor")));
        records.assign(admin,id,target);
        var advisor=new Session("a","school","advisor",target.roles(),List.of("school"));
        db.update("insert into care_note(tenant,case_id,note_id,actor,content_text,created_at) values(?,?,?,?,?,?)",
            "school",id,"n","counselor","private note",time.get());
        assertFalse(records.list(advisor).getFirst().containsKey("sessionId"));
        assertTrue(records.notes(advisor,id).isEmpty());
        records.apply(advisor,id,"acknowledge","");
        records.apply(advisor,id,"notes","contact attempted");
        assertEquals(1,records.notes(advisor,id).size());
        assertThrows(ResponseStatusException.class,()->records.apply(advisor,id,"close","reason"));
    }

    @Test void recipientLookupRequiresSecretAndUsesRiskOwnedScope() throws Exception {
        var c=a.begin(student("school","student"),null,"run","hello","local",false);
        a.risk(c,"rule");
        String event=db.queryForObject("select event_id from care_risk",String.class);
        var seen=new java.util.concurrent.atomic.AtomicReference<String>();
        var status=new java.util.concurrent.atomic.AtomicInteger(200);
        var server=com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1",0),0);
        server.createContext("/internal/duty/recipients",exchange->{
            seen.set(exchange.getRequestURI().toString());
            byte[] body="[\"counselor\"]".getBytes(java.nio.charset.StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(status.get(),body.length);
            try(var out=exchange.getResponseBody()) { out.write(body); }
        });
        server.start();
        try {
            var lookup=new CareRiskRecipients(db,"test-secret","http://127.0.0.1:"+server.getAddress().getPort(),JsonMapper.builder().build(),null);
            assertThrows(ResponseStatusException.class,()->lookup.recipients("wrong",event,"school"));
            assertThrows(ResponseStatusException.class,()->lookup.recipients("test-secret",event,"other"));
            assertNull(seen.get());
            assertEquals(List.of("counselor"),lookup.recipients("test-secret",event,"school").get("recipients"));
            assertEquals("/internal/duty/recipients?tenant=school&campus=campus&department=dept",seen.get());
            status.set(503);
            assertEquals(503,assertThrows(ResponseStatusException.class,()->lookup.recipients("test-secret",event,"school")).getStatusCode().value());
        } finally { server.stop(0); }
    }

    @Test void handoffRequiresCurrentAdvisorContactAndExplicitTransferPreservesState() {
        var c=a.begin(student("school","student"),null,"run","hello","local",false);
        a.risk(c,"rule");a.complete(c,result());
        String id=db.queryForObject("select case_id from care_case",String.class);
        var records=new CareRecords(db,a,new JdbcTransactionManager(source));
        var admin=new Session("a","school","admin",List.of(new Grant("SCHOOL_ADMIN","campus","dept",null)),List.of("school"));
        var advisorGrant=new Grant("ADVISOR","campus","dept","advisor");
        var advisor=new Session("a","school","advisor",List.of(advisorGrant),List.of("school"));
        var advisorMember=new com.solaceai.api.identity.IdentityContracts.Member("advisor","a","n","campus","dept",List.of(advisorGrant));
        var counselorGrant=new Grant("COUNSELOR","campus","dept","counselor");
        var counselor=new com.solaceai.api.identity.IdentityContracts.Member("counselor","a","n","campus","dept",List.of(counselorGrant));
        records.assign(admin,id,advisorMember);
        assertThrows(ResponseStatusException.class,()->records.handoff(advisor,id));
        records.apply(advisor,id,"acknowledge","");
        records.assign(admin,id,advisorMember);
        assertEquals("ACKNOWLEDGED",db.queryForObject("select state from care_case",String.class));
        assertThrows(ResponseStatusException.class,()->records.handoff(advisor,id));
        assertThrows(ResponseStatusException.class,()->records.assign(admin,id,counselor));
        assertThrows(ResponseStatusException.class,()->records.handoff(admin,id));
        records.apply(advisor,id,"notes","contact attempted");
        assertEquals("PENDING_ASSIGNMENT",records.handoff(advisor,id).get("status"));
        assertThrows(ResponseStatusException.class,()->records.handoff(advisor,id));
        records.assign(admin,id,counselor);
        var worker=new Session("a","school","counselor",List.of(counselorGrant),List.of("school"));
        records.apply(worker,id,"acknowledge","");
        var replacementGrant=new Grant("COUNSELOR","campus","dept","replacement");
        var replacement=new com.solaceai.api.identity.IdentityContracts.Member("replacement","a","n","campus","dept",List.of(replacementGrant));
        assertThrows(ResponseStatusException.class,()->records.transfer(worker,id,replacement,"REF-123"));
        assertThrows(ResponseStatusException.class,()->records.transfer(admin,id,replacement,"free text"));
        records.transfer(admin,id,replacement,"REF-123");
        assertEquals("ASSIGNED",db.queryForObject("select state from care_case",String.class));
        assertTrue(records.list(worker).isEmpty());
        var next=new Session("a","school","replacement",List.of(replacementGrant),List.of("school"));
        records.apply(next,id,"acknowledge","");
        records.transfer(admin,id,replacement,"REF-123");
        assertEquals("ACKNOWLEDGED",db.queryForObject("select state from care_case",String.class));
        assertEquals(1,db.queryForObject("select count(*) from care_case_transfer",Integer.class));
    }
    @Test void p3DoesNotGrantAdvisorAccessOrAssignment() {
        var c=a.begin(student("school","student"),null,"run","hello","local",false);
        a.risk(c,"rule");a.complete(c,result());
        String id=db.queryForObject("select case_id from care_case",String.class);
        var records=new CareRecords(db,a,new JdbcTransactionManager(source),true,false);
        var admin=new Session("a","school","admin",List.of(new Grant("SCHOOL_ADMIN","campus","dept",null)),List.of("school"));
        var grant=new Grant("ADVISOR","campus","dept","advisor");
        var target=new com.solaceai.api.identity.IdentityContracts.Member("advisor","a","n","campus","dept",List.of(grant));
        assertThrows(ResponseStatusException.class,()->records.assign(admin,id,target));
        db.update("update care_case set assignee='advisor',state='ASSIGNED'");
        var advisor=new Session("a","school","advisor",List.of(grant),List.of("school"));
        assertTrue(records.list(advisor).isEmpty());
        assertThrows(ResponseStatusException.class,()->records.handoff(advisor,id));
    }

    @Test void workbookFailureCannotChangeRiskOrOutbox() throws Exception {
        var c=a.begin(student("school","student"),null,"run","synthetic","local",false);
        a.risk(c,"rule");
        String event=db.queryForObject("select event_id from care_risk",String.class);
        var metadata=Map.<String,Object>of("eventId",event,"source","rule","status","PENDING",
            "createdAt",time.get(),"runId","must-not-export","memberId","must-not-export");
        var failing=new java.io.OutputStream() {
            public void write(int b) throws java.io.IOException { throw new java.io.IOException("synthetic failure"); }
        };
        assertThrows(java.io.IOException.class,()->RiskWorkbook.write(failing,List.of(metadata)));
        assertEquals("PENDING",db.queryForObject("select state from care_outbox",String.class));
        assertEquals(1,db.queryForObject("select count(*) from care_risk",Integer.class));
        var output=new java.io.ByteArrayOutputStream();
        RiskWorkbook.write(output,List.of(metadata));
        String sheet="";
        try(var zip=new java.util.zip.ZipInputStream(new java.io.ByteArrayInputStream(output.toByteArray()))) {
            java.util.zip.ZipEntry entry;
            while((entry=zip.getNextEntry())!=null) if(entry.getName().equals("xl/worksheets/sheet1.xml"))
                sheet=new String(zip.readAllBytes(),java.nio.charset.StandardCharsets.UTF_8);
        }
        assertTrue(sheet.contains(event));
        assertFalse(sheet.contains("must-not-export"));
        assertFalse(sheet.contains("<f"));
        var malicious=Map.<String,Object>of("eventId","=1+1","source","rule","status","PENDING","createdAt",time.get());
        assertThrows(IllegalArgumentException.class,()->RiskWorkbook.write(new java.io.ByteArrayOutputStream(),List.of(malicious)));
        assertThrows(IllegalArgumentException.class,()->RiskWorkbook.write(new java.io.ByteArrayOutputStream(),Collections.nCopies(5001,metadata)));
    }


    @Test void checkpointsAreScopedAndFencedAcrossTakeoverAndErasure() {
        var student=student("school-a","m");
        var first=a.begin(student,null,"r","question","local",false);
        String key=CareStore.hash("prompt");
        a.checkpoint(first,"classification",key,"正常");
        var other=b.begin(student("school-b","m"),null,"r","question","local",false);
        assertTrue(b.restore(other,"classification",key).isEmpty());
        time.addAndGet(180001);
        var second=b.begin(student,null,"r","question","local",false);
        assertEquals("正常",b.restore(second,"classification",key).orElseThrow());
        assertTrue(b.restore(second,"classification",CareStore.hash("changed")).isEmpty());
        assertThrows(ResponseStatusException.class,()->a.restore(first,"classification",key));
        assertThrows(ResponseStatusException.class,()->a.checkpoint(first,"classification",key,"stale"));
        b.complete(second,result());
        assertEquals(0,db.queryForObject("select count(*) from care_checkpoint",Integer.class));
        var next=a.begin(student,second.session(),"r2","question","local",false);
        a.checkpoint(next,"reviewed_answer",key,"answer");
        a.hide("school-a","m",next.session());
        assertEquals(0,db.queryForObject("select count(*) from care_checkpoint",Integer.class));
        assertThrows(ResponseStatusException.class,()->a.checkpoint(next,"reviewed_answer",key,"stale"));
    }
    @Test void abandonedCheckpointsExpireAndMemoryDeletionPurgesThem() {
        var s=student("school","member");
        String key=CareStore.hash("prompt");
        var c=a.begin(s,null,"turn","hello","local",false);
        a.checkpoint(c,"classification",key,"正常");
        a.abandon(c);
        time.addAndGet(900001);
        b.expireCheckpoints();
        var resumed=b.begin(s,null,"turn","hello","local",false);
        assertTrue(b.restore(resumed,"classification",key).isEmpty());
        b.checkpoint(resumed,"reviewed_answer",key,"answer");
        long memory=((Number)b.remember("school","member","test").get("id")).longValue();
        b.deleteMemory("school","member",memory);
        assertEquals(0,db.queryForObject("select count(*) from care_checkpoint",Integer.class));
        assertThrows(ResponseStatusException.class,()->b.restore(resumed,"reviewed_answer",key));
    }
}
