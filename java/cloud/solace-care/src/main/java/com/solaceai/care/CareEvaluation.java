package com.solaceai.care;

import jakarta.servlet.http.HttpServletRequest;
import java.util.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Profile;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.ObjectMapper;

/** Explicit synthetic fixture scope only. No request parameter selects an account. */
@RestController
@Profile({"p3","test"})
@ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareEvaluation {
    private final CareIdentity identity;
    private final CareStore store;
    private final JdbcTemplate db;
    private final ObjectMapper mapper;
    private final String tenant,member;

    public CareEvaluation(CareIdentity identity,CareStore store,JdbcTemplate db,ObjectMapper mapper,
            @Value("${solace.evaluation.synthetic-tenant:}") String tenant,
            @Value("${solace.evaluation.synthetic-member:}") String member) {
        this.identity=identity;this.store=store;this.db=db;this.mapper=mapper;
        this.tenant=tenant;this.member=member;
    }

    @Transactional
    @GetMapping("/api/admin/evaluation/runs/{runId}")
    public Map<String,Object> export(HttpServletRequest request,@PathVariable String runId) {
        var s=identity.verify(request);
        if(tenant.isBlank() || member.isBlank() || !tenant.equals(s.tenantId())
                || s.roles().stream().noneMatch(g->"SCHOOL_ADMIN".equals(g.role())
                    && g.campusId()==null && g.departmentId()==null))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        var rows=db.queryForList("""
                select r.user_text,r.answer_text,r.report_text,r.model_path,r.evidence_json,t.trace_id,
                       case when k.event_id is null then 'unflagged' else 'high' end as risk_level
                from care_turn r join care_run_trace t on r.tenant=t.tenant and r.member_id=t.member_id and r.run_id=t.run_id
                left join care_risk k on r.tenant=k.tenant and r.member_id=k.member_id and r.run_id=k.run_id
                where r.tenant=? and r.member_id=? and r.run_id=? and r.state='DONE'
                """,tenant,member,runId);
        if(rows.size()!=1) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        var row=rows.getFirst();
        var steps=db.queryForList("select stage,outcome from care_trace_step where trace_id=? order by ordinal_num",row.get("trace_id"));
        var hits=Arrays.asList(mapper.readValue((String)row.get("evidence_json"),AgentPort.Evidence[].class));
        var result=new LinkedHashMap<String,Object>();
        result.put("schema","mindbridge-evaluation-v1");
        result.put("targetBackend","java");
        result.put("id",runId);
        result.put("user_input",row.get("user_text"));
        result.put("response",row.get("answer_text"));
        result.put("risk",row.get("risk_level"));
        result.put("intent",steps.stream().filter(x->"selection".equals(x.get("stage")))
                .map(x->x.get("outcome").toString()).findFirst().orElse("unknown"));
        result.put("actions",steps.stream().map(x->x.get("stage")).toList());
        result.put("evidence",hits.stream().map(h->Map.of("id",h.id(),"title",h.title(),"content",h.text())).toList());
        result.put("retrieved_contexts",hits.stream().map(AgentPort.Evidence::text).toList());
        result.put("receipt",Map.of("status","DONE","hasAnswer",row.get("answer_text")!=null,
                "hasReport",!Objects.toString(row.get("report_text"),"").isBlank(),"hasTrace",!steps.isEmpty()));
        result.put("meta",Map.of("modelBackend",row.get("model_path"),"evidenceScope","prompt_candidates",
                "redacted",false,"degraded",steps.stream().anyMatch(x->Set.of("degraded","over_budget",
                        "structured_review_unavailable","classifier_unavailable").contains(x.get("outcome")))));
        store.audit(tenant,s.memberId(),"EVALUATION_EXPORT",runId);
        return result;
    }
}
