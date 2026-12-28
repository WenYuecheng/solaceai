package com.solaceai.notify;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import com.solaceai.api.identity.IdentityContracts.Session;
import java.util.*;

@RestController
@RequestMapping("/api/v2/notifications")
@org.springframework.context.annotation.Profile({"p3","test"})
@ConditionalOnProperty(name={"solace.p3-enabled","solace.p4-enabled"},havingValue="true")
public class NotifyAdmin {
    private final NotifyIdentity identity;
    private final NotifyStore store;
    private final CareClient care;
    private final DeliveryDiagnostics diagnostics;
    public NotifyAdmin(NotifyIdentity identity,NotifyStore store,CareClient care,DeliveryDiagnostics diagnostics) {
        this.identity=identity;this.store=store;this.care=care;this.diagnostics=diagnostics;
    }
    private Session admin(HttpServletRequest request) {
        Session s=identity.verify(request);
        if(s.roles().stream().noneMatch(g->"SCHOOL_ADMIN".equals(g.role())&&g.campusId()==null&&g.departmentId()==null))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        return s;
    }
    @GetMapping("/tasks") public List<Map<String,Object>> tasks(HttpServletRequest request) {
        return store.tasks(admin(request).tenantId(),false);
    }
    @GetMapping("/status") public Map<String,Object> status(HttpServletRequest request) {
        admin(request);
        return diagnostics.status();
    }
    @PostMapping("/test") public Map<String,Object> test(HttpServletRequest request,
            @RequestBody(required=false) Map<String,Object> body) {
        var s=admin(request);
        if(!request.getParameterMap().isEmpty() || body!=null && !body.isEmpty())
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Test accepts no destination or content");
        return diagnostics.test(s.tenantId(),s.memberId());
    }
    @GetMapping("/dead-letters") public List<Map<String,Object>> dead(HttpServletRequest request) {
        var tenant=admin(request).tenantId();
        var visible=new ArrayList<Map<String,Object>>();
        for(var row:store.deadLetters(tenant)) {
            try {
                care.risk(new Contracts.Event(tenant,(String)row.get("eventId"),"CARE_RISK_REGISTERED",1));
                visible.add(row);
            } catch(IllegalStateException | IllegalArgumentException unavailableOrInvalid) {
                // Unverified broker input never becomes visible to a school.
            }
        }
        return visible;
    }
    public record Resolution(String decision,String evidence) {}
    @PostMapping("/tasks/{id}/resolve") public Map<String,Boolean> resolve(HttpServletRequest request,@PathVariable String id,@RequestBody Resolution body) {
        var s=admin(request);
        store.resolve(s.tenantId(),id,s.memberId(),body.decision(),body.evidence());
        return Map.of("resolved",true);
    }
    @PostMapping("/dead-letters/{id}/retry") public Map<String,Boolean> retry(HttpServletRequest request,@PathVariable String id) {
        var s=admin(request);
        String event=store.deadEvent(s.tenantId(),id);
        var e=new Contracts.Event(s.tenantId(),event,"CARE_RISK_REGISTERED",1);
        var risk=care.risk(e);
        if(risk.recipients().isEmpty()) throw new ResponseStatusException(HttpStatus.CONFLICT,"No current duty recipient");
        store.recoverDead(s.tenantId(),id,s.memberId(),e,risk);
        return Map.of("retried",true);
    }
}
