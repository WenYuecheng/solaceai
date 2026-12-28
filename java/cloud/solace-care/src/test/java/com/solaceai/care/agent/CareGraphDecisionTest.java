package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.*;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import static org.junit.jupiter.api.Assertions.*;

class CareGraphDecisionTest {
    static class Events implements com.solaceai.care.AgentPort.Observer {
        public void risk(String source) { fail("Unexpected risk"); }
        public void event(String type,Object data) {}
    }
    static GraphAgent graph(ModelGateway model,AtomicInteger searches,boolean dynamic) {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";DB_CLOSE_DELAY=-1","sa","");
        var governance=new AgentGovernance(new JdbcTemplate(ds),new DataSourceTransactionManager(ds),200000,2000000,200000000);
        var policy=new AgentPolicy();
        KnowledgeClient knowledge=(secret,q)->{
            searches.incrementAndGet();
            return new KnowledgeClient.Reply(List.of(new KnowledgeClient.Hit("id","doc","资料",1,"source")),Map.of());
        };
        var tools=new ScopedTools(knowledge,governance,policy,"secret",new HospitalDirectory(JsonMapper.builder().build(),""));
        var agent=new GraphAgent(model,policy,tools,governance,new ContextBudget(policy),
                new ReplyReview(JsonMapper.builder().build()),new ScopedMcp(tools),1,2);
        agent.setDynamicDecisions(dynamic);
        return agent;
    }
    @Test void localSelectorUsesObservedStatusAndCannotChooseOutsideRequest() {
        List<String> selectors=new ArrayList<>();
        AtomicInteger searches=new AtomicInteger();
        ModelGateway model=(path,auth,alias,messages)->{
            if (alias.equals("solace-emotion")) return new ModelGateway.Completion("正常",1,1);
            if (messages.getFirst().content().contains("本地工具决策器")) {
                assertEquals("local",path); assertFalse(auth);
                String prompt=messages.getLast().content(); selectors.add(prompt);
                assertFalse(prompt.contains("PRIVATE_MEMORY"));
                if (selectors.size()==1) return new ModelGateway.Completion("{\"action\":\"search_memory\"}",1,1);
                if (selectors.size()==2) {
                    assertTrue(prompt.contains("search_memory=completed"));
                    return new ModelGateway.Completion("{\"action\":\"search_knowledge\"}",1,1);
                }
                return new ModelGateway.Completion("{\"action\":\"final\"}",1,1);
            }
            if (messages.getFirst().content().contains("独立审核"))
                return new ModelGateway.Completion("{\"safe\":true}",1,1);
            return new ModelGateway.Completion("建议休息",1,1);
        };
        var input=new Input("tenant","member","session","run","我有压力，想看资料和偏好","cloud",true,
                "PRIVATE_MEMORY","PRIVATE_SUMMARY",List.of());
        assertEquals("建议休息",graph(model,searches,true).run(input,new Events()).answer());
        assertEquals(2,selectors.size());
        assertEquals(1,searches.get());
    }
    @Test void invalidActionFallsBackToScopedRules() {
        AtomicInteger searches=new AtomicInteger(), decisions=new AtomicInteger();
        ModelGateway model=(path,auth,alias,messages)->{
            if (alias.equals("solace-emotion")) return new ModelGateway.Completion("正常",1,1);
            if (messages.getFirst().content().contains("本地工具决策器")) {
                decisions.incrementAndGet();
                return new ModelGateway.Completion("{\"action\":\"delete_memory\",\"tenantId\":\"other\"}",1,1);
            }
            return new ModelGateway.Completion("建议休息",1,1);
        };
        var in=new Input("tenant","member","session","run","我有压力，想看资料","local",false,"","",List.of());
        assertEquals("建议休息",graph(model,searches,true).run(in,new Events()).answer());
        assertEquals(1,decisions.get()); assertEquals(1,searches.get());
    }
    @Test void finalActionCanStopBeforeRetrieval() {
        AtomicInteger searches=new AtomicInteger();
        ModelGateway model=(path,auth,alias,messages)->{
            if (alias.equals("solace-emotion")) return new ModelGateway.Completion("正常",1,1);
            if (messages.getFirst().content().contains("本地工具决策器"))
                return new ModelGateway.Completion("{\"action\":\"final\"}",1,1);
            return new ModelGateway.Completion("建议休息",1,1);
        };
        var in=new Input("tenant","member","session","run","我有压力，想看资料","local",false,"","",List.of());
        assertEquals("建议休息",graph(model,searches,true).run(in,new Events()).answer());
        assertEquals(0,searches.get());
    }
}
