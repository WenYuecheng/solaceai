package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.api.identity.ResourcePolicy;
import com.solaceai.api.identity.ResourcePolicy.Resource;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Profile;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;

@RestController
@Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("${solace.p3-enabled:false} and ${solace.p4-enabled:false}")
public class CareRiskReview {
    private final CareIdentity identity;
    private final CareStore store;
    private final JdbcTemplate db;
    private final TransactionTemplate tx;
    public CareRiskReview(CareIdentity identity,CareStore store,JdbcTemplate db,PlatformTransactionManager manager) {
        this.identity=identity;this.store=store;this.db=db;this.tx=new TransactionTemplate(manager);
    }
    private boolean allowed(Session s,Map<String,Object> r) {
        var resource=new Resource(s.tenantId(),(String)r.get("campus"),(String)r.get("department"),null);
        return s.roles().stream().anyMatch(g->ResourcePolicy.canManageMembers(s.tenantId(),g,resource));
    }
    private String gapId(String tenant,String member,String run) {
        return "review-"+CareStore.hash(tenant+"\n"+member+"\n"+run).substring(0,48);
    }
    private List<Map<String,Object>> risks(String tenant) { return risks(tenant,false); }
    private List<Map<String,Object>> risks(String tenant,boolean limited) {
        return db.queryForList("select r.event_id,r.run_id,r.source_name,r.case_state,r.created_at,s.campus,s.department from care_risk r join care_turn t on t.tenant=r.tenant and t.member_id=r.member_id and t.run_id=r.run_id join care_session s on s.tenant=t.tenant and s.member_id=t.member_id and s.session_id=t.session_id where r.tenant=?"+(limited?" limit 5001":""),tenant);
    }
    private List<Map<String,Object>> gaps(String tenant) { return gaps(tenant,false); }
    private List<Map<String,Object>> gaps(String tenant,boolean limited) {
        return db.queryForList("select v.member_id,v.run_id,v.state,v.created_at,s.campus,s.department from care_recovery_review v join care_turn t on t.tenant=v.tenant and t.member_id=v.member_id and t.run_id=v.run_id join care_session s on s.tenant=t.tenant and s.member_id=t.member_id and s.session_id=t.session_id where v.tenant=?"+(limited?" limit 5001":""),tenant);
    }
    @GetMapping("/api/care/risks")
    public List<Map<String,Object>> list(HttpServletRequest request) {
        return rows(identity.verify(request),false);
    }
    private List<Map<String,Object>> rows(Session s,boolean limited) {
        var result=new ArrayList<Map<String,Object>>();
        var risks=risks(s.tenantId(),limited);
        var gaps=gaps(s.tenantId(),limited);
        if(limited && (risks.size()>5000 || gaps.size()>5000)) throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE);
        for(var r:risks) if(allowed(s,r)) {
            String id=(String)r.get("event_id");
            boolean reviewed=!db.queryForList("select reference_id from care_risk_review_action where tenant=? and reference_id=?",s.tenantId(),id).isEmpty();
            result.add(Map.of("eventId",id,"runId",r.get("run_id"),"source",r.get("source_name"),
                "status",reviewed?"REVIEWED":r.get("case_state"),"createdAt",r.get("created_at")));
        }
        for(var r:gaps) if(allowed(s,r) && !"RESOLVED".equals(r.get("state"))) {
            String id=gapId(s.tenantId(),(String)r.get("member_id"),(String)r.get("run_id"));
            result.add(Map.of("eventId",id,"runId",r.get("run_id"),"source","unknown",
                "status",r.get("state"),"createdAt",r.get("created_at")));
        }
        return result;
    }
    @GetMapping("/api/care/risks/export.xlsx")
    public org.springframework.http.ResponseEntity<byte[]> export(HttpServletRequest request) {
        Session s=identity.verify(request);
        if(s.tenantId()==null || s.roles().stream().noneMatch(g->"SCHOOL_ADMIN".equals(g.role())))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        var visible=rows(s,true);
        if(visible.size()>5000) throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE);
        try {
            var output=new java.io.ByteArrayOutputStream();
            RiskWorkbook.write(output,visible);
            store.audit(s.tenantId(),s.memberId(),"RISK_EXPORT",CareStore.id());
            return org.springframework.http.ResponseEntity.ok()
                .header("Content-Disposition","attachment; filename=risks.xlsx")
                .header("Cache-Control","no-store")
                .contentType(org.springframework.http.MediaType.parseMediaType("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))
                .body(output.toByteArray());
        } catch(java.io.IOException e) { throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR,"Export unavailable"); }
    }
    public record Review(String reason) {}
    @PostMapping("/api/care/risks/{eventId}/review")
    public Map<String,Object> review(HttpServletRequest request,@PathVariable String eventId,@RequestBody Review body) {
        Session s=identity.verify(request);
        if(body==null || body.reason()==null || !body.reason().matches("REF-[A-Z0-9_-]{1,48}"))
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        return tx.execute(st->{
            boolean gap=eventId.startsWith("review-");
            boolean permitted=gap ? gaps(s.tenantId()).stream().anyMatch(r->allowed(s,r)
                && eventId.equals(gapId(s.tenantId(),(String)r.get("member_id"),(String)r.get("run_id"))))
                : risks(s.tenantId()).stream().anyMatch(r->allowed(s,r) && eventId.equals(r.get("event_id")));
            if(!permitted) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
            // Serialize repeated reviews on a stable tenant-owned row.
            if(gap) {
                for(var r:gaps(s.tenantId())) if(eventId.equals(gapId(s.tenantId(),(String)r.get("member_id"),(String)r.get("run_id"))))
                    db.queryForList("select run_id from care_recovery_review where tenant=? and member_id=? and run_id=? for update",
                        s.tenantId(),r.get("member_id"),r.get("run_id"));
            } else db.queryForList("select event_id from care_risk where tenant=? and event_id=? for update",s.tenantId(),eventId);
            if(db.queryForList("select reference_id from care_risk_review_action where tenant=? and reference_id=?",s.tenantId(),eventId).isEmpty()) {
                db.update("insert into care_risk_review_action(tenant,reference_id,actor,reason_text,created_at) values(?,?,?,?,?)",
                    s.tenantId(),eventId,s.memberId(),body.reason(),System.currentTimeMillis());
                if(gap) for(var r:gaps(s.tenantId())) if(eventId.equals(gapId(s.tenantId(),(String)r.get("member_id"),(String)r.get("run_id"))))
                    db.update("update care_recovery_review set state='REVIEWED' where tenant=? and member_id=? and run_id=?",
                        s.tenantId(),r.get("member_id"),r.get("run_id"));
                store.audit(s.tenantId(),s.memberId(),"RISK_REVIEWED",eventId);
            }
            return Map.of("reviewed",true);
        });
    }
}
