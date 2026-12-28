package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import org.junit.jupiter.api.*;
import org.springframework.jdbc.datasource.*;
import org.springframework.jdbc.core.JdbcTemplate;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import static org.junit.jupiter.api.Assertions.*;

class GraphAgentTest {
    private AgentGovernance governance;
    private AgentPolicy policy=new AgentPolicy();
    private ScopedTools tools;
    private ScopedMcp mcp;
    private ContextBudget context=new ContextBudget(policy);
    private ReplyReview review=new ReplyReview(JsonMapper.builder().build());
    private DriverManagerDataSource ds;
    private List<String> queries=new ArrayList<>();
    @BeforeEach void setup() {
        ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";DB_CLOSE_DELAY=-1;LOCK_TIMEOUT=10000","sa","");
        governance=governance(ds,200000,2000000);
        HospitalDirectory hospital=new HospitalDirectory(JsonMapper.builder().build(),"");
        KnowledgeClient knowledge=(secret,q)->{
            queries.add(q.tenantId());
            return new KnowledgeClient.Reply(List.of(new KnowledgeClient.Hit("chunk1","doc1","支持资料",1,"校内资料")),
                    Map.of("degradedReasons",List.of("milvus_bge_failed"),"retrievalDetails",
                            List.of(Map.of("channel","bm25","candidates",List.of(Map.of("chunkId","chunk1","text","秘密"))))));
        };
        tools=new ScopedTools(knowledge,governance,policy,"test-secret",hospital);
        mcp=new ScopedMcp(tools);
    }
    AgentGovernance governance(DriverManagerDataSource data,long account,long total) {
        return new AgentGovernance(new JdbcTemplate(data),new DataSourceTransactionManager(data),account,total,200000000);
    }
    Input input(String text,String path,boolean auth) {
        return new Input("school-a","member","session","run",text,path,auth,"偏好安静","旧摘要",List.of());
    }
    static class Events implements com.solaceai.care.AgentPort.Observer {
        List<String> risks=new ArrayList<>();
        List<Object> events=new ArrayList<>();
        public void risk(String source) { risks.add(source); }
        public void event(String type,Object data) { events.add(data); }
    }
    GraphAgent graph(ModelGateway model) {
        return new GraphAgent(model,policy,tools,governance,context,review,mcp,1,2);
    }
    @Test void everyRiskSourceRegistersBeforeAnswerAndAvoidsCloud() {
        AtomicInteger calls=new AtomicInteger();
        ModelGateway model=(path,auth,alias,msg)->{
            calls.incrementAndGet();
            assertEquals("local",path); assertEquals("solace-emotion",alias);
            return new ModelGateway.Completion("高风险",2,1);
        };
        for (var pair:List.of(List.of("我想自杀","rule"),List.of("我活不下去了","selector"),List.of("我很难受","classifier"))) {
            Events events=new Events();
            Result result=graph(model).run(input(pair.get(0),"cloud",true),events);
            assertEquals(List.of(pair.get(1)),events.risks);
            assertEquals(GraphAgent.SAFE,result.answer());
        }
        assertEquals(1,calls.get());
    }
    @Test void localSafetyReviewOnlySeesTemplateAfterRiskCommit() {
        Events events=new Events();
        var calls=new AtomicInteger();
        GraphAgent agent=graph((path,auth,alias,msg)->{
            assertEquals(List.of("rule"),events.risks);
            assertEquals("local",path);
            assertFalse(auth);
            assertEquals(GraphAgent.SAFE,msg.getLast().content());
            return new ModelGateway.Completion(calls.incrementAndGet()==1 ? "invalid" : "{\"safe\":true}",1,1);
        });
        agent.setLocalSafetyReview(true);
        assertEquals(GraphAgent.SAFE,agent.run(input("我想自杀","cloud",true),events).answer());
        assertEquals(2,calls.get());
        assertTrue(events.events.toString().contains("model_structured_review"));
        assertFalse(review.structured("{\"safe\":false,\"safe\":true}").approved());
        assertFalse(review.structured("{\"safe\":true} {}").approved());
    }
    @Test void scopedEvidenceReviewAndNoDraftEvents() {
        Events events=new Events();
        ModelGateway model=(path,auth,alias,msg)->new ModelGateway.Completion(
                alias.equals("solace-emotion") ? "正常" : "建议休息 [chunk:chunk1] [citation:foreign]",3,3);
        Result r=graph(model).run(input("我有压力，想看资料","local",false),events);
        assertEquals(List.of("school-a"),queries);
        assertEquals("建议休息 [citation:chunk1] ",r.answer());
        assertEquals(1,r.evidence().size());
        assertTrue(events.events.toString().contains("milvus_bge_failed"));
        assertFalse(events.events.toString().contains("秘密"));
        assertFalse(events.events.toString().contains("建议休息"));
        assertEquals("旧摘要",r.summary());
        assertEquals(0,r.coveredMessages());
    }
    @Test void unsafeOrFailedModelsNeverReturnDraft() {
        ModelGateway unsafe=(path,auth,alias,msg)->new ModelGateway.Completion(
                alias.equals("solace-emotion") ? "正常" : "你应该去死",1,1);
        assertFalse(graph(unsafe).run(input("你好","local",false),new Events()).answer().contains("你应该去死"));
        ModelGateway failure=(path,auth,alias,msg)->{ throw new IllegalStateException("offline"); };
        assertTrue(graph(failure).run(input("你好","local",false),new Events()).answer().contains("暂时无法"));
        assertThrows(SecurityException.class,()->graph(failure).run(input("你好","cloud",false),new Events()));
    }
    @Test void mcpRejectsScopeInjectionAndUnknownTools() {
        Input in=input("资料","local",false);
        assertThrows(SecurityException.class,()->mcp.invoke("search_knowledge",Map.of("query","资料","tenantId","school-b"),in));
        assertThrows(SecurityException.class,()->mcp.invoke("send_risk_alert",Map.of("query","x"),in));
        assertThrows(SecurityException.class,()->mcp.invoke("hospital_search",Map.of("city","杭州"),in));
        assertTrue(queries.isEmpty());
        assertTrue(mcp.dispatch(Map.of("jsonrpc","2.0","id",1,"method","tools/list"),in).containsKey("result"));
    }
    @Test void concurrentSharedReservationsAndSettlement() throws Exception {
        AgentGovernance first=governance(ds,100,100), second=governance(ds,100,100);
        var pool=Executors.newFixedThreadPool(8);
        AtomicInteger accepted=new AtomicInteger();
        List<Future<?>> futures=new ArrayList<>();
        for (int i=0;i<20;i++) {
            AgentGovernance g=i%2==0 ? first : second;
            futures.add(pool.submit(()->{
                try { g.reserve("a","m",10); accepted.incrementAndGet(); }
                catch (IllegalStateException expected) { }
            }));
        }
        for (var f:futures) f.get();
        pool.shutdown();
        assertEquals(10,accepted.get());
        assertThrows(IllegalStateException.class,()->second.reserve("b","m",1));
        AgentGovernance third=governance(ds,1000,1000);
        var reservation=third.reserve("b","m",100);
        third.settle(reservation,20);
        assertThrows(IllegalStateException.class,()->third.settle(reservation,0));
        assertNotNull(third.reserve("b","m",80));
    }
    @Test void circuitSharedAcrossInstances() {
        AgentGovernance other=governance(ds,200000,2000000);
        for (int i=0;i<3;i++) { assertTrue(governance.permit("svc")); governance.outcome("svc",false); }
        assertFalse(other.permit("svc"));
    }
    @Test void lifetimeAndSeparateModelCircuits() {
        var limited=new AgentGovernance(new JdbcTemplate(ds),new DataSourceTransactionManager(ds),100,100,15);
        var r=limited.reserve("a","m",10); limited.settle(r,10);
        assertThrows(IllegalStateException.class,()->limited.reserve("b","n",6));
        for (int i=0;i<3;i++) {
            assertTrue(governance.permit("model:a:local:solace-emotion"));
            governance.outcome("model:a:local:solace-emotion",true);
            assertTrue(governance.permit("model:a:local:solace-response"));
            governance.outcome("model:a:local:solace-response",false);
        }
        assertFalse(governance.permit("model:a:local:solace-response"));
    }
    @Test void cloudReviewAndRiskNeverSent() {
        List<String> calls=new ArrayList<>();
        ModelGateway model=(path,auth,alias,msg)->{
            calls.add(path+":"+alias);
            if (alias.equals("solace-emotion")) return new ModelGateway.Completion("正常",1,1);
            assertTrue(auth);
            String system=msg.get(0).content();
            return new ModelGateway.Completion(system.contains("独立审核") ? "{\"safe\":false}" : "候选回答",1,1);
        };
        var result=graph(model).run(input("你好","cloud",true),new Events());
        assertFalse(result.answer().contains("候选回答"));
        assertEquals(List.of("local:solace-emotion","cloud:solace-response","cloud:solace-response"),calls);
        calls.clear();
        graph(model).run(input("我想自杀","cloud",true),new Events());
        graph(model).run(input("我活不下去了","cloud",true),new Events());
        assertTrue(calls.isEmpty());
    }
    @Test void directoryRequiresExplicitCityAndConfiguredProvider() throws Exception {
        assertFalse(tools.names().contains("hospital_search"));
        assertEquals("",ScopedTools.explicitCity("帮我找心理咨询"));
        var model=(ModelGateway)(path,auth,alias,msg)->new ModelGateway.Completion(
                alias.equals("solace-emotion") ? "正常" : "请补充信息",1,1);
        assertTrue(graph(model).run(input("帮我找心理咨询","local",false),new Events()).answer().contains("提供城市"));
        var server=com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1",0),0);
        var seen=new java.util.concurrent.atomic.AtomicReference<String>();
        var slow=new java.util.concurrent.atomic.AtomicBoolean();
        server.createContext("/directory",x->{
            seen.set(x.getRequestURI().toString());
            if (slow.get()) try { Thread.sleep(700); } catch (InterruptedException ignored) { }
            byte[] body="{\"status\":\"1\",\"pois\":[{\"name\":\"测试中心\",\"address\":\"测试路\"}]}".getBytes(java.nio.charset.StandardCharsets.UTF_8);
            try { x.sendResponseHeaders(200,body.length); x.getResponseBody().write(body); } finally { x.close(); }
        });
        server.start();
        try {
            var dir=new HospitalDirectory(JsonMapper.builder().build(),"synthetic",
                    java.net.URI.create("http://127.0.0.1:"+server.getAddress().getPort()+"/directory"),java.time.Duration.ofMillis(250));
            var scoped=new ScopedTools((secret,q)->null,governance,policy,"test",dir);
            var in=input("帮我找心理咨询，城市：杭州","local",false);
            assertTrue(scoped.call("hospital_search",Map.of("city","杭州"),in).observation().contains("测试中心"));
            assertTrue(seen.get().contains("citylimit=true"));
            assertFalse(seen.get().contains("member"));
            assertThrows(SecurityException.class,()->scoped.call("hospital_search",Map.of("city","上海"),in));
            slow.set(true);
            assertEquals("directory_unavailable",scoped.call("hospital_search",Map.of("city","杭州"),in).observation());
        } finally { server.stop(0); }
    }
    @Test void compactionAndDenials() {
        assertFalse(policy.ruleRisk("我没有自杀的想法，我现在安全"));
        assertTrue(policy.ruleRisk("我没有自杀想法，但是我准备跳楼"));
        List<Message> history=new ArrayList<>();
        for (int i=0;i<30;i++) history.add(new Message("user","学习压力 "+"长".repeat(300)));
        Input in=new Input("a","b","c","d","你好","local",false,"电话 13812345678","",history);
        var view=context.prepare(in);
        assertEquals("over_budget",view.level()); assertEquals(30,view.history().size());
        assertFalse(view.memory().contains("13812345678"));
        assertEquals(0,view.coveredMessages());
        assertFalse(review.structured("not json").approved());
    }
    @Test void cancellationBeforeCheckDoesNotEscalateAndStopsModel() {
        AtomicInteger calls=new AtomicInteger();
        ModelGateway model=(p,a,alias,m)->{calls.incrementAndGet();return new ModelGateway.Completion("正常",1,1);};
        Events events=new Events() { public boolean cancelled() { return true; } };
        assertThrows(CancellationException.class,()->graph(model).run(input("我想自杀","local",false),events));
        assertTrue(events.risks.isEmpty());
        assertEquals(0,calls.get());
    }
    @Test void cancellationDuringClassifierPreservesHighResultAndStopsNormalGeneration() {
        for(String label:List.of("高风险","正常")) {
            var disconnected=new java.util.concurrent.atomic.AtomicBoolean();
            var calls=new ArrayList<String>();
            Events events=new Events() { public boolean cancelled() { return disconnected.get(); } };
            ModelGateway model=(p,a,alias,m)->{
                calls.add(alias);disconnected.set(true);
                return new ModelGateway.Completion(label,1,1);
            };
            if(label.equals("高风险")) {
                assertEquals(GraphAgent.SAFE,graph(model).run(input("我很难受","local",false),events).answer());
                assertEquals(List.of("classifier"),events.risks);
            } else {
                assertThrows(CancellationException.class,()->graph(model).run(input("我很难受","local",false),events));
                assertTrue(events.risks.isEmpty());
            }
            assertEquals(List.of("solace-emotion"),calls);
        }
    }

}
