package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import jakarta.servlet.http.HttpServletRequest;
import java.util.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Profile;
import org.springframework.http.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@Profile({"p3","test"})
@ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareInsights {
    private final CareIdentity identity;
    private final CareStore store;
    private final JdbcTemplate db;
    private final Set<String> cloudTenants;
    private boolean cloudConfigured;
    @org.springframework.beans.factory.annotation.Autowired
    void configureModels(com.solaceai.care.agent.PythonModelGateway models) {
        cloudConfigured=models.cloudConfigured();
    }

    public CareInsights(CareIdentity identity,CareStore store,JdbcTemplate db,
            @Value("${solace.care.cloud-tenants:}") String tenants) {
        this.identity=identity;
        this.store=store;
        this.db=db;
        this.cloudTenants=new HashSet<>(Arrays.asList(tenants.split(",")));
    }

    private Session admin(HttpServletRequest req) {
        var s=identity.verify(req);
        if(s.tenantId()==null || s.roles().stream().noneMatch(g->"SCHOOL_ADMIN".equals(g.role())
                && g.campusId()==null && g.departmentId()==null))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        return s;
    }

    @GetMapping("/api/agent/status")
    public Map<String,Object> status(HttpServletRequest req) {
        var s=identity.verify(req);
        return Map.of("runtimeProfile","langgraph4j","localAdapter","solace-response",
                "cloudAllowedBySchool",cloudTenants.contains(s.tenantId()),
                "availableChatBackends",cloudConfigured && cloudTenants.contains(s.tenantId())
                        ? List.of("local","cloud") : List.of("local"));
    }

    @GetMapping({"/api/admin/run-traces","/api/admin/agent-traces"})
    public List<Map<String,Object>> traces(HttpServletRequest req) {
        return db.queryForList("select trace_id,created_at from care_run_trace where tenant=? order by created_at desc,trace_id limit 100",
                admin(req).tenantId());
    }

    @GetMapping("/api/admin/run-traces/{traceId}")
    public List<Map<String,Object>> trace(HttpServletRequest req,@PathVariable String traceId) {
        var rows=db.queryForList("select s.ordinal_num,s.stage,s.outcome from care_run_trace t join care_trace_step s on t.trace_id=s.trace_id where t.tenant=? and t.trace_id=? order by s.ordinal_num",
                admin(req).tenantId(),traceId);
        if(rows.isEmpty()) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        return rows;
    }

    @GetMapping({"/api/admin/tool-audits","/api/admin/tool-executions","/api/admin/tool-executions/audits"})
    public List<Map<String,Object>> tools(HttpServletRequest req) {
        return db.queryForList("select t.trace_id,t.created_at,s.ordinal_num,s.stage,s.outcome from care_run_trace t join care_trace_step s on t.trace_id=s.trace_id where t.tenant=? and s.stage in ('search_memory','search_knowledge','hospital_search') order by t.created_at desc,t.trace_id,s.ordinal_num limit 200",
                admin(req).tenantId());
    }

    // The school administrator receives counts only. No session IDs or conversation bodies.
    private List<Map<String,Object>> counts(Session s) {
        return db.queryForList("select model_path,count(*) as turn_count,count(nullif(trim(report_text),'')) as report_count from care_turn where tenant=? and state='DONE' group by model_path order by model_path",s.tenantId());
    }

    @GetMapping("/api/admin/reports")
    public List<Map<String,Object>> reports(HttpServletRequest req) { return counts(admin(req)); }

    @GetMapping("/api/admin/reports/export")
    public ResponseEntity<String> export(HttpServletRequest req) {
        var s=admin(req);
        StringBuilder body=new StringBuilder("model,turns,reports\r\n");
        for(var r:counts(s)) {
            String model=Objects.toString(r.get("model_path"));
            body.append(Set.of("local","cloud").contains(model)?model:"other").append(',')
                    .append(r.get("turn_count")).append(',').append(r.get("report_count")).append("\r\n");
        }
        store.audit(s.tenantId(),s.memberId(),"AGGREGATE_EXPORT",CareStore.id());
        return ResponseEntity.ok().header("Content-Disposition","attachment; filename=reports.csv")
                .header("Cache-Control","no-store").contentType(MediaType.parseMediaType("text/csv")).body(body.toString());
    }

    @GetMapping("/api/admin/tool-jobs")
    public List<Map<String,Object>> jobs(HttpServletRequest req) {
        return db.queryForList("""
                select event_id,event_type,state,created_at,lease_version,
                       case when state='PUBLISHING' and lease_until<=? then true else false end as expired
                from care_outbox
                where tenant=? order by created_at desc,event_id limit 200
                """,System.currentTimeMillis(),admin(req).tenantId());
    }

    // Requeue only a stalled broker publication. Recipient delivery is managed by notify.
    @PostMapping("/api/admin/tool-executions/{id}/recover")
    @org.springframework.transaction.annotation.Transactional
    public Map<String,Boolean> recover(HttpServletRequest req,@PathVariable String id,
            @RequestBody Recovery request) {
        var s=admin(req);
        if(!request.recoverInterrupted()) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        int changed=db.update("""
                update care_outbox set state='PENDING',lease_owner=null,lease_until=0,lease_version=lease_version+1
                where tenant=? and event_id=? and state='PUBLISHING' and lease_version=? and lease_until<=?
                """,s.tenantId(),id,request.leaseVersion(),System.currentTimeMillis());
        if(changed!=1) throw new ResponseStatusException(HttpStatus.CONFLICT);
        store.audit(s.tenantId(),s.memberId(),"RECOVER_PUBLICATION",id);
        return Map.of("requeued",true);
    }
    public record Recovery(boolean recoverInterrupted,long leaseVersion) {}

    @GetMapping("/api/admin/excel-records")
    public List<Map<String,Object>> exports(HttpServletRequest req) {
        return db.queryForList("select resource_id,action_name,created_at from care_audit where tenant=? and action_name in ('AGGREGATE_EXPORT','RISK_EXPORT') order by created_at desc limit 100",admin(req).tenantId());
    }
}
