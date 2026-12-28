package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/internal")
public class InternalIdentityController {
    private final IdentityService service;
    private final org.springframework.jdbc.core.JdbcTemplate db;
    private final String secret;
    @Value("${solace.p3-enabled:false}") private boolean p3;
    @Value("${solace.p4-enabled:false}") private boolean p4;
    public InternalIdentityController(IdentityService service,org.springframework.jdbc.core.JdbcTemplate db,@Value("${solace.internal-secret}") String secret) {
        this.service=service;this.db=db;this.secret=secret;
    }
    private void check(String supplied) {
        if(!InternalAccess.authorized(secret,supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
    }
    @GetMapping("/accounts/{id}/exists")
    public boolean exists(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@PathVariable String id) {
        check(supplied);
        return db.queryForObject("select count(*) from identity_account where account_id=? and state='ACTIVE'",Integer.class,id)==1;
    }
    @GetMapping("/duty/recipients")
    public java.util.List<String> recipients(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,
        @RequestParam String tenant,@RequestParam String campus,@RequestParam(required=false) String department) {
        check(supplied);
        if(!p3 || !p4) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        if(tenant.isBlank() || campus.isBlank() || !service.tenantReady(tenant)) return java.util.List.of();
        long now=System.currentTimeMillis();
        var candidates=db.queryForList("select d.member_id from identity_duty d join identity_member m on m.member_id=d.member_id and m.tenant_id=d.tenant_id join identity_account a on a.account_id=m.account_id where d.tenant_id=? and d.campus_id=? and (d.department_id is null or d.department_id=?) and d.enabled=1 and d.starts_at<=? and d.ends_at>? and m.state='ACTIVE' and a.state='ACTIVE' and m.campus_id=? order by d.member_id",
            String.class,tenant,campus,department,now,now,campus);
        var resource=new com.solaceai.api.identity.ResourcePolicy.Resource(tenant,campus,department,null);
        return candidates.stream().filter(id->service.grants(id).stream().anyMatch(g->
            "COUNSELOR".equals(g.role()) && id.equals(g.assigneeId())
            && com.solaceai.api.identity.ResourcePolicy.inScope(tenant,g,resource))).toList();
    }
    public record Token(String token) {}
    @PostMapping("/session/verify")
    public Session verify(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,
            @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestBody Token token) {
        check(supplied);
        Session session=service.session(token.token());
        if(session.tenantId()!=null && !session.tenantId().equals(expected)) throw IdentityService.denied();
        return session;
    }
}
