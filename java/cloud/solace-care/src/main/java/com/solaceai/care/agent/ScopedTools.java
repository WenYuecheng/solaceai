package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import java.util.*;

/** In-process MCP-style tool catalog. Scope is supplied by care, never by model arguments. */
@Component
public class ScopedTools {
    private final KnowledgeClient knowledge;
    private final AgentGovernance governance;
    private final AgentPolicy policy;
    private final String secret;
    private final HospitalDirectory hospitals;
    public ScopedTools(KnowledgeClient knowledge, AgentGovernance governance, AgentPolicy policy,
                       @Value("${solace.internal.secret:}") String secret, HospitalDirectory hospitals) {
        this.knowledge=knowledge; this.governance=governance; this.policy=policy; this.secret=secret; this.hospitals=hospitals;
    }
    public List<String> names() { return hospitals.enabled() ? List.of("search_knowledge","search_memory","hospital_search") : List.of("search_knowledge","search_memory"); }
    public record ToolResult(List<Evidence> evidence,String observation,Map<String,Object> details) {
        public ToolResult(List<Evidence> evidence,String observation) { this(evidence,observation,Map.of("degradedReasons",List.of(observation))); }
    }
    public static String explicitCity(String text) {
        var m=java.util.regex.Pattern.compile("城市[：:]\\s*([\\p{IsHan}]{2,12})(?:[，。,.\\s]|$)").matcher(text);
        return m.find() ? m.group(1) : "";
    }
    public static boolean requestsDirectory(String text) {
        return text.matches("(?s).*(心理咨询|心理医院|心理门诊).*")
                && text.matches("(?s).*(查找|搜索|帮我找|推荐|查询|找一家|找个).*");
    }
    public ToolResult call(String name,Map<String,Object> args,Input input) {
        if (!names().contains(name) || args.size()!=1) throw new IllegalArgumentException("Invalid tool or arguments");
        if (input.tenantId()==null || input.memberId()==null || input.tenantId().isBlank() || input.memberId().isBlank())
            throw new SecurityException("Missing tool scope");
        if (name.equals("hospital_search")) {
            if (!(args.get("city") instanceof String city) || !city.equals(explicitCity(input.text()))
                    || !requestsDirectory(input.text()))
                throw new SecurityException("Explicit city and directory request required");
            String circuit="hospital:"+input.tenantId();
            if (!governance.permit(circuit)) return new ToolResult(List.of(),"directory_circuit_open");
            try {
                String answer=hospitals.search(city); governance.outcome(circuit,true);
                return new ToolResult(List.of(),policy.project(answer,600),Map.of());
            } catch (RuntimeException e) {
                governance.outcome(circuit,false); return new ToolResult(List.of(),"directory_unavailable");
            }
        }
        if (!(args.get("query") instanceof String q) || q.isBlank() || q.length()>500)
            throw new IllegalArgumentException("Invalid query");
        if (name.equals("search_memory")) {
            // Care provides only this member's authorized memory snapshot.
            String memory=policy.project(input.memory(),600);
            return new ToolResult(List.of(),memory.isBlank() ? "memory_unavailable" : memory);
        }
        if (secret.isBlank()) return new ToolResult(List.of(),"knowledge_unconfigured");
        String circuit="knowledge:"+input.tenantId();
        if (!governance.permit(circuit)) return new ToolResult(List.of(),"knowledge_circuit_open");
        try {
            var reply=knowledge.search(secret,new KnowledgeClient.Query(input.tenantId(),policy.project(q,500),4));
            List<Evidence> hits=new ArrayList<>();
            if (reply!=null && reply.hits()!=null) for (var h:reply.hits()) {
                if (h==null || h.id()==null || !h.id().matches("[A-Za-z0-9_.:-]{1,100}") || h.text()==null || h.text().isBlank()) continue;
                if (hits.stream().noneMatch(e->e.id().equals(h.id())))
                    hits.add(new Evidence(h.id(),policy.project(h.source(),160),policy.project(h.text(),700)));
                if (hits.size()==4) break;
            }
            governance.outcome(circuit,true);
            return new ToolResult(List.copyOf(hits),hits.isEmpty() ? "knowledge_empty" : "knowledge_available",safeDetails(reply));
        } catch (RuntimeException e) {
            governance.outcome(circuit,false);
            return new ToolResult(List.of(),"knowledge_unavailable");
        }
    }
    private Map<String,Object> safeDetails(KnowledgeClient.Reply reply) {
        Map<String,Object> result=new LinkedHashMap<>();
        Map<String,Object> raw=reply==null || reply.details()==null ? Map.of() : reply.details();
        List<String> reasons=new ArrayList<>();
        if (raw.get("degradedReasons") instanceof List<?> list) for (Object v:list)
            if (v instanceof String s && s.matches("[a-z_]{1,80}")) reasons.add(s);
        result.put("degradedReasons",reasons);
        List<Map<String,Object>> groups=new ArrayList<>();
        if (raw.get("retrievalDetails") instanceof List<?> list) for (Object v:list) {
            if (!(v instanceof Map<?,?> group) || groups.size()>=12) continue;
            Map<String,Object> g=new LinkedHashMap<>();
            for (String field:List.of("channel","method")) if (group.get(field) instanceof String s)
                g.put(field,policy.project(s,80));
            for (String field:List.of("queryIndex","total")) if (group.get(field) instanceof Number n) g.put(field,n);
            List<Map<String,Object>> candidates=new ArrayList<>();
            if (group.get("candidates") instanceof List<?> rows) for (Object row:rows) {
                if (!(row instanceof Map<?,?> m) || candidates.size()>=20) continue;
                Map<String,Object> c=new LinkedHashMap<>();
                for (String field:List.of("chunkId","source")) if (m.get(field) instanceof String s)
                    c.put(field,policy.project(s,100));
                for (String field:List.of("rank","score")) if (m.get(field) instanceof Number n) c.put(field,n);
                candidates.add(c);
            }
            g.put("candidates",candidates); groups.add(g);
        }
        result.put("retrievalDetails",groups);
        return result;
    }
}
