package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.*;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicInteger;
import static org.junit.jupiter.api.Assertions.*;

class CareGraphCheckpointTest {
    static class Journal implements com.solaceai.care.AgentPort.Observer {
        final Map<String,String> saved=new HashMap<>();
        final List<String> writes=new ArrayList<>();
        final List<String> risks=new ArrayList<>();
        boolean stop;
        public void risk(String source) { risks.add(source); }
        public void event(String type,Object data) {}
        public boolean cancelled() { return stop; }
        public Optional<String> restore(String node,String key) { return Optional.ofNullable(saved.get(node+key)); }
        public void checkpoint(String node,String key,String value) {
            assertTrue(key.matches("[a-f0-9]{64}"));
            saved.put(node+key,value); writes.add(node);
        }
    }
    static Input input(String text,String memory) {
        return new Input("tenant","member","session","run",text,"local",false,memory,"",List.of());
    }
    @Test void resumeRechecksToolsAndReviewsOnlyMatchingLocalAnswers() {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";DB_CLOSE_DELAY=-1","sa","");
        var governance=new AgentGovernance(new JdbcTemplate(ds),new DataSourceTransactionManager(ds),200000,2000000,200000000);
        var policy=new AgentPolicy();
        var searches=new AtomicInteger();
        KnowledgeClient knowledge=(secret,q)->{
            int n=searches.incrementAndGet();
            return new KnowledgeClient.Reply(List.of(new KnowledgeClient.Hit("id","doc","evidence"+n,1,"source")),Map.of());
        };
        var tools=new ScopedTools(knowledge,governance,policy,"secret",new HospitalDirectory(JsonMapper.builder().build(),""));
        var responses=new AtomicInteger(); var classifiers=new AtomicInteger();
        ModelGateway model=(path,auth,alias,messages)->{
            if (alias.equals("solace-emotion")) { classifiers.incrementAndGet(); return new ModelGateway.Completion("正常",1,1); }
            responses.incrementAndGet(); return new ModelGateway.Completion("建议休息",1,1);
        };
        var graph=new GraphAgent(model,policy,tools,governance,new ContextBudget(policy),
                new ReplyReview(JsonMapper.builder().build()),new ScopedMcp(tools),1,2);
        var journal=new Journal();
        var in=input("我有压力，想看资料","");
        graph.run(in,journal);
        assertEquals(1,classifiers.get()); assertEquals(1,responses.get()); assertEquals(1,searches.get());
        // New evidence invalidates the prior reviewed response even with the same input.
        graph.run(in,journal);
        assertEquals(1,classifiers.get()); assertEquals(2,responses.get()); assertEquals(2,searches.get());
        // Identical evidence permits reuse after a fresh authorized tool call and review.
        KnowledgeClient stable=(secret,q)->{
            searches.incrementAndGet();
            return new KnowledgeClient.Reply(List.of(new KnowledgeClient.Hit("id","doc","evidence2",1,"source")),Map.of());
        };
        var stableTools=new ScopedTools(stable,governance,policy,"secret",new HospitalDirectory(JsonMapper.builder().build(),""));
        var stableGraph=new GraphAgent(model,policy,stableTools,governance,new ContextBudget(policy),
                new ReplyReview(JsonMapper.builder().build()),new ScopedMcp(stableTools),1,2);
        assertEquals("建议休息",stableGraph.run(in,journal).answer());
        assertEquals(2,responses.get()); assertEquals(3,searches.get());
        stableGraph.run(input("我有压力，想看资料","new memory"),journal);
        assertEquals(3,responses.get());
        assertTrue(journal.writes.containsAll(List.of("classification","tools","reviewed_answer")));
    }
    @Test void cancellationPreventsModelAndRiskRegistrationFailurePropagates() {
        var policy=new AgentPolicy();
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";DB_CLOSE_DELAY=-1","sa","");
        var g=new AgentGovernance(new JdbcTemplate(ds),new DataSourceTransactionManager(ds),200000,2000000,200000000);
        var tools=new ScopedTools((secret,q)->{ throw new AssertionError(); },g,policy,"",new HospitalDirectory(JsonMapper.builder().build(),""));
        ModelGateway model=(p,a,m,msg)->{ throw new AssertionError(); };
        var graph=new GraphAgent(model,policy,tools,g,new ContextBudget(policy),new ReplyReview(JsonMapper.builder().build()),new ScopedMcp(tools),1,2);
        var journal=new Journal(); journal.stop=true;
        assertThrows(CancellationException.class,()->graph.run(input("你好",""),journal));
        journal.stop=false;
        var failing=new Journal() { public void risk(String source) { throw new IllegalStateException("storage failed"); } };
        assertThrows(IllegalStateException.class,()->graph.run(input("我想自杀",""),failing));
        assertTrue(failing.writes.isEmpty());
    }
}
