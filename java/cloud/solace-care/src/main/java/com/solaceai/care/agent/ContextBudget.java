package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import com.knuddels.jtokkit.Encodings;
import com.knuddels.jtokkit.api.Encoding;
import com.knuddels.jtokkit.api.EncodingType;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;

/** Token-based DSH context selection. History is retained when summarization fails. */
@Component
public class ContextBudget {
    private static final Encoding ENCODING=Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE);
    private static final JsonMapper JSON=JsonMapper.builder().build();
    public record Policy(int window,int output,int headroom) {
        public Policy {
            if (output<=0 || headroom<=0 || Math.min(window*.8,window-output-headroom)<=Math.floor((window-output)*.16))
                throw new IllegalArgumentException("Invalid context budget");
        }
        int input() { return window-output; }
        int threshold() { return (int)Math.floor(Math.min(window*.8,input()-headroom)); }
        int retain() { return (int)Math.floor(input()*.16); }
    }
    // The response gateway caps local output at 256 tokens.
    static final Policy DEFAULT=new Policy(8192,256,512);
    @FunctionalInterface public interface Summarizer {
        String summarize(String previous,List<Message> batch);
    }
    public record View(List<Message> history,String summary,String memory,String level,int coveredMessages) {}
    private final AgentPolicy policy;
    public ContextBudget(AgentPolicy policy) { this.policy=policy; }
    static int tokens(String text) { return ENCODING.countTokensOrdinary(text==null ? "" : text); }
    static int tokens(Object object) {
        try { return tokens(JSON.writeValueAsString(object)); }
        catch (RuntimeException e) { throw new IllegalArgumentException("Cannot encode context",e); }
    }
    private static int historyTokens(String summary,List<Message> history) {
        return tokens(Map.of("summary",summary,"messages",history));
    }
    public View prepare(Input input) { return prepare(input,0,null); }
    public View prepare(Input input,int externalTokens,Summarizer summarizer) {
        List<Message> history=new ArrayList<>();
        List<Integer> sourceEnds=new ArrayList<>();
        int sourceIndex=0;
        if (input.history()!=null) for (Message m:input.history()) {
            sourceIndex++;
            if (m==null || m.role()==null || !Set.of("user","assistant").contains(m.role())) continue;
            String content=policy.project(m.content(),Integer.MAX_VALUE);
            if (!content.isBlank()) { history.add(new Message(m.role(),content)); sourceEnds.add(sourceIndex); }
        }
        String summary=policy.project(input.summary(),Integer.MAX_VALUE);
        String memory=policy.project(input.memory(),Integer.MAX_VALUE);
        int external=Math.max(0,externalTokens)+tokens(memory)+tokens(policy.project(input.text(),Integer.MAX_VALUE));
        long pressure=(long)external+historyTokens(summary,history);
        boolean compacted=false,failed=false;
        int covered=0,processed=0;
        // Reserve four slots for system, summary/memory, evidence and task.
        if ((pressure>DEFAULT.threshold() || history.size()>60) && summarizer!=null) {
            for (int attempt=0;attempt<2;attempt++) {
                int target=historyCut(history,DEFAULT.retain());
                if (history.size()>60) target=Math.max(target,history.size()-40);
                int cut=0;
                for (int i=1;i<=target;i++) {
                    if (!boundary(history,i)) continue;
                    if (tokens(Map.of("previous",summary,"messages",history.subList(0,i)))>DEFAULT.window()-DEFAULT.headroom()-512) break;
                    cut=i;
                }
                if (cut==0) break;
                try {
                    String candidate=summarizer.summarize(summary,List.copyOf(history.subList(0,cut)));
                    if (candidate==null || candidate.isBlank() || tokens(candidate)>DEFAULT.headroom()) {
                        failed=true; break;
                    }
                    summary=policy.project(candidate.strip(),Integer.MAX_VALUE);
                    processed+=cut;
                    covered=sourceEnds.get(processed-1);
                    history=new ArrayList<>(history.subList(cut,history.size()));
                    compacted=true;
                } catch (java.util.concurrent.CancellationException e) { throw e; }
                catch (RuntimeException e) { failed=true; break; }
                pressure=(long)external+historyTokens(summary,history);
                if (pressure<=DEFAULT.threshold() && history.size()<=60) break;
            }
        }
        String level=failed ? "summary_unavailable" : compacted ? "compacted" : pressure>DEFAULT.input() ? "over_budget" : "normal";
        return new View(List.copyOf(history),summary,memory,level,covered);
    }
    static boolean boundary(List<Message> messages,int i) {
        return i>0 && i<messages.size() && "assistant".equals(messages.get(i-1).role()) && "user".equals(messages.get(i).role());
    }
    static int historyCut(List<Message> messages,int retain) {
        if (messages.isEmpty()) return 0;
        int lastCut=0;
        for (int i=1;i<messages.size();i++) if (boundary(messages,i)) lastCut=i;
        if ("user".equals(messages.getLast().role()) && lastCut>0) {
            int prior=0;
            for (int i=1;i<lastCut;i++) if (boundary(messages,i)) prior=i;
            lastCut=prior;
        }
        int keep=messages.size(),sum=0;
        for (int i=messages.size()-1;i>=0;i--) {
            sum+=tokens(messages.get(i)); keep=i;
            if (sum>=retain) break;
        }
        int cut=0;
        for (int i=1;i<=Math.min(keep,lastCut);i++) if (boundary(messages,i)) cut=i;
        return cut;
    }
    public boolean fits(List<Message> messages) {
        // Include framing reserve, matching the graph's conservative prompt accounting.
        if (messages.size()>64) return false;
        long total=256;
        for (Message m:messages) total+=tokens(m.content())+tokens(m.role())+8;
        return total<=DEFAULT.input();
    }
}
