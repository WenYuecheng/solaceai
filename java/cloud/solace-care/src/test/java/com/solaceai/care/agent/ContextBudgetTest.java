package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import org.junit.jupiter.api.Test;
import java.util.*;
import tools.jackson.databind.json.JsonMapper;
import java.util.concurrent.CancellationException;
import static org.junit.jupiter.api.Assertions.*;

class ContextBudgetTest {
    final ContextBudget budget=new ContextBudget(new AgentPolicy());
    Input input(List<Message> history,String path) {
        return new Input("tenant","member","session","run","当前问题",path,true,"私人偏好","已覆盖摘要",history);
    }
    List<Message> longHistory() {
        List<Message> history=new ArrayList<>();
        for (int i=0;i<35;i++) {
            history.add(new Message("user","问题"+i+" 长内容 ".repeat(120)));
            history.add(new Message("assistant","回应"+i+" 支持 ".repeat(100)));
        }
        return history;
    }
    @Test void noPressureKeepsAllMessagesAndSummary() {
        var history=List.of(new Message("user","你好"),new Message("assistant","你好"));
        var view=budget.prepare(input(history,"local"),0,(p,b)->{ fail("No summary expected"); return ""; });
        assertEquals(history,view.history()); assertEquals("已覆盖摘要",view.summary());
        assertEquals(0,view.coveredMessages());
    }
    @Test void shortTurnsRespectAdapterMessageLimitBeforeTokenPressure() {
        var history=new ArrayList<Message>();
        for(int i=0;i<35;i++) {
            history.add(new Message("user","a"));
            history.add(new Message("assistant","b"));
        }
        assertFalse(budget.fits(history));
        var view=budget.prepare(input(history,"local"),0,(previous,batch)->"短轮次摘要");
        assertTrue(view.history().size()<=60);
        assertEquals(history.subList(view.coveredMessages(),history.size()),view.history());
    }
    @Test void successfulSummaryCutsOnlyCompleteTurnsAndReportsCoverage() {
        var history=longHistory();
        var calls=new ArrayList<List<Message>>();
        var view=budget.prepare(input(history,"local"),0,(previous,batch)->{
            calls.add(batch); return "摘要"+calls.size();
        });
        assertTrue(calls.size()>=1 && calls.size()<=2);
        assertTrue(view.coveredMessages()>0 && view.coveredMessages()%2==0);
        assertEquals(history.subList(view.coveredMessages(),history.size()),view.history());
        assertEquals("摘要"+calls.size(),view.summary());
        for (var batch:calls) {
            assertEquals("user",batch.getFirst().role());
            assertEquals("assistant",batch.getLast().role());
        }
    }
    @Test void failedOrOversizedSummaryNeverDropsHistory() {
        var history=longHistory();
        for (ContextBudget.Summarizer summarizer:List.<ContextBudget.Summarizer>of(
                (p,b)->{ throw new IllegalStateException("offline"); },(p,b)->"超".repeat(2000))) {
            var view=budget.prepare(input(history,"local"),0,summarizer);
            assertEquals(history,view.history()); assertEquals("已覆盖摘要",view.summary());
            assertEquals(0,view.coveredMessages()); assertEquals("summary_unavailable",view.level());
            assertFalse(budget.fits(view.history()));
        }
        assertThrows(CancellationException.class,()->budget.prepare(input(history,"local"),0,(p,b)->{ throw new CancellationException(); }));
    }
    @Test void danglingUserTurnAndInvalidRolesAreNeverSplit() {
        var history=new ArrayList<>(longHistory());
        history.add(new Message("user","未回答")); history.add(new Message("system","不可信"));
        var view=budget.prepare(input(history,"local"),0,(p,b)->"摘要");
        assertEquals("未回答",view.history().getLast().content());
        assertFalse(view.history().stream().anyMatch(m->m.role().equals("system")));
        assertEquals(0,view.coveredMessages()%2);
    }
    @Test void secondSummaryFailurePreservesFirstSuccessfulCoverage() {
        var history=longHistory();
        var count=new java.util.concurrent.atomic.AtomicInteger();
        var view=budget.prepare(input(history,"local"),0,(previous,batch)->{
            if (count.incrementAndGet()>1) throw new IllegalStateException("offline");
            return "第一次摘要";
        });
        assertTrue(view.coveredMessages()>0);
        assertEquals("第一次摘要",view.summary());
        assertEquals(history.subList(view.coveredMessages(),history.size()),view.history());
    }
    @Test void cloudNeverReceivesPrivateContextAndNeverRunsPrivateSummarizer() {
        var ds=new org.springframework.jdbc.datasource.DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";DB_CLOSE_DELAY=-1","sa","");
        var governance=new AgentGovernance(new org.springframework.jdbc.core.JdbcTemplate(ds),
                new org.springframework.jdbc.datasource.DataSourceTransactionManager(ds),200000,2000000,200000000);
        var policy=new AgentPolicy();
        var tools=new ScopedTools((secret,q)->null,governance,policy,"",new HospitalDirectory(JsonMapper.builder().build(),""));
        var calls=new ArrayList<String>();
        ModelGateway model=(path,auth,alias,messages)->{
            calls.add(path);
            if (alias.equals("solace-emotion")) return new ModelGateway.Completion("正常",1,1);
            assertEquals("cloud",path);
            String prompt=messages.toString();
            assertFalse(prompt.contains("私人偏好")); assertFalse(prompt.contains("已覆盖摘要"));
            assertFalse(prompt.contains("长内容"));
            return new ModelGateway.Completion(messages.getFirst().content().contains("独立审核") ? "{\"safe\":true}" : "建议休息",1,1);
        };
        var graph=new GraphAgent(model,policy,tools,governance,budget,
                new ReplyReview(JsonMapper.builder().build()),new ScopedMcp(tools),1,2);
        var result=graph.run(input(longHistory(),"cloud"),new com.solaceai.care.AgentPort.Observer() {
            public void risk(String source) { fail("Unexpected risk"); }
            public void event(String type,Object data) {}
        });
        assertEquals(0,result.coveredMessages()); assertEquals("已覆盖摘要",result.summary());
        assertEquals(List.of("local","cloud","cloud"),calls);
    }
}
