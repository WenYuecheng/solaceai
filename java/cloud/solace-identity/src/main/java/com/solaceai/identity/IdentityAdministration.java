package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.*;
import com.solaceai.api.identity.ResourcePolicy.Grant;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.util.*;

@Service
public class IdentityAdministration {
    final IdentityService identity;
    final JdbcTemplate db;
    @org.springframework.beans.factory.annotation.Value("${solace.p3-enabled:false}") private boolean p3;
    @org.springframework.beans.factory.annotation.Value("${solace.p4-enabled:false}") private boolean p4;
    private void requireDuty() {
        if(!p3 || !p4) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
    }
    IdentityAdministration(IdentityService identity, JdbcTemplate db) { this.identity=identity; this.db=db; }
    public record AccountInput(String username,String password,Boolean requiresSetup,String email) {}
    public record MemberInput(String accountId,String number,String campusId,String departmentId,List<String> roles) {}
    public record RolesInput(List<String> roles) {}
    public record CampusInput(String campusId,String name) {}
    public record DepartmentInput(String departmentId,String campusId,String name) {}
    static void valid(boolean ok) { if(!ok) throw new ResponseStatusException(HttpStatus.BAD_REQUEST); }
    static boolean text(String s) { return s!=null && !s.isBlank() && s.length()<=100; }
    boolean covers(Grant g,String campus,String department) {
        return "SCHOOL_ADMIN".equals(g.role()) && (g.campusId()==null || g.campusId().equals(campus))
            && (g.departmentId()==null || g.departmentId().equals(department));
    }
    void scope(Session s,String campus,String department) {
        if(s.tenantId()==null || s.roles().stream().noneMatch(g->covers(g,campus,department))) throw IdentityService.denied();
    }
    void organization(String tenant,String campus,String department) {
        if(campus!=null && db.queryForObject("select count(*) from identity_campus where tenant_id=? and campus_id=?",Integer.class,tenant,campus)!=1) throw IdentityService.denied();
        if(department!=null && (campus==null || db.queryForObject("select count(*) from identity_department where tenant_id=? and campus_id=? and department_id=?",Integer.class,tenant,campus,department)!=1)) throw IdentityService.denied();
    }
    void assign(String member,String campus,String department,List<String> roles) {
        valid(roles!=null && !roles.isEmpty() && roles.size()==new HashSet<>(roles).size());
        if(roles.stream().anyMatch(r->r==null || !Set.of("STUDENT","COUNSELOR","ADVISOR").contains(r))) throw IdentityService.denied();
        for(String role:roles) db.update("insert into identity_grant(grant_id,member_id,role_name,campus_id,department_id,assignee_id) values(?,?,?,?,?,?)",
            IdentityService.id(),member,role,campus,department,role.equals("STUDENT")?null:member);
    }
    @Transactional
    public Object account(Session s,AccountInput body) {
        identity.requirePlatform(s);
        valid(body!=null && text(body.username()) && body.username().matches("[A-Za-z0-9_.-]+") && body.password()!=null
            && body.password().length()>=12 && body.password().getBytes(StandardCharsets.UTF_8).length<=72);
        valid(!Boolean.TRUE.equals(body.requiresSetup()) || body.email()!=null);
        String email=body.email()==null?null:CodeSecurity.email(body.email());
        String id=IdentityService.id();
        try {
            db.update("insert into identity_account(account_id,username,password_hash,state,requires_setup,email) values(?,?,?,'ACTIVE',?,?)",
                id,body.username(),new org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder().encode(body.password()),Boolean.TRUE.equals(body.requiresSetup()),email);
        } catch(DuplicateKeyException e) { throw new ResponseStatusException(HttpStatus.CONFLICT); }
        return Map.of("accountId",id,"username",body.username());
    }
    @Transactional
    public Member create(Session s,MemberInput body) {
        valid(body!=null && text(body.accountId()) && text(body.number()));
        scope(s,body.campusId(),body.departmentId());
        organization(s.tenantId(),body.campusId(),body.departmentId());
        if(db.queryForObject("select count(*) from identity_account where account_id=? and state='ACTIVE'",Integer.class,body.accountId())!=1) throw IdentityService.missing();
        String member=IdentityService.id();
        try {
            db.update("insert into identity_member(member_id,tenant_id,account_id,number,campus_id,department_id,state) values(?,?,?,?,?,?,'ACTIVE')",
                member,s.tenantId(),body.accountId(),body.number(),body.campusId(),body.departmentId());
            assign(member,body.campusId(),body.departmentId(),body.roles());
        } catch(DuplicateKeyException e) { throw new ResponseStatusException(HttpStatus.CONFLICT); }
        return identity.member(s,member);
    }
    void editable(Member m) {
        if(m.roles().stream().anyMatch(g->"SCHOOL_ADMIN".equals(g.role()))) throw IdentityService.denied();
    }
    void invalidate(String account,String tenant) {
        db.update("delete from identity_session where account_id=? and tenant_id=?",account,tenant);
    }
    @Transactional
    public void revoke(Session s,String id) {
        Member m=identity.member(s,id);scope(s,m.campusId(),m.departmentId());editable(m);
        db.update("update identity_member set state='REVOKED' where member_id=? and tenant_id=?",id,s.tenantId());
        invalidate(m.accountId(),s.tenantId());
    }
    @Transactional
    public Member roles(Session s,String id,RolesInput body) {
        Member m=identity.member(s,id);scope(s,m.campusId(),m.departmentId());editable(m);
        valid(body!=null);
        db.update("delete from identity_grant where member_id=?",id);
        assign(id,m.campusId(),m.departmentId(),body.roles());
        invalidate(m.accountId(),s.tenantId());
        return identity.member(s,id);
    }
    @Transactional
    public Object campus(Session s,CampusInput body) {
        scope(s,null,null); valid(body!=null && text(body.campusId()) && text(body.name()));
        try { db.update("insert into identity_campus(tenant_id,campus_id,name) values(?,?,?)",s.tenantId(),body.campusId(),body.name()); }
        catch(DuplicateKeyException e) { throw new ResponseStatusException(HttpStatus.CONFLICT); }
        return body;
    }
    @Transactional
    public Object department(Session s,DepartmentInput body) {
        valid(body!=null && text(body.departmentId()) && text(body.campusId()) && text(body.name()));
        scope(s,body.campusId(),body.departmentId()); organization(s.tenantId(),body.campusId(),null);
        try { db.update("insert into identity_department(tenant_id,department_id,campus_id,name) values(?,?,?,?)",s.tenantId(),body.departmentId(),body.campusId(),body.name()); }
        catch(DuplicateKeyException e) { throw new ResponseStatusException(HttpStatus.CONFLICT); }
        return body;
    }

    public record DutyInput(String memberId,boolean enabled,long startsAt,long endsAt) {}
    @Transactional
    public Object duty(Session s,DutyInput body) {
        requireDuty();
        valid(body!=null && text(body.memberId()) && body.startsAt()>=0 && body.endsAt()>body.startsAt());
        Member m=identity.member(s,body.memberId());
        scope(s,m.campusId(),m.departmentId());
        if(m.campusId()==null || m.roles().stream().noneMatch(g->"COUNSELOR".equals(g.role()) && m.memberId().equals(g.assigneeId())))
            throw IdentityService.denied();
        db.update("delete from identity_duty where tenant_id=? and member_id=?",s.tenantId(),m.memberId());
        db.update("insert into identity_duty(tenant_id,member_id,campus_id,department_id,enabled,starts_at,ends_at) values(?,?,?,?,?,?,?)",
            s.tenantId(),m.memberId(),m.campusId(),m.departmentId(),body.enabled()?1:0,body.startsAt(),body.endsAt());
        return Map.of("updated",true);
    }
    public List<Map<String,Object>> duties(Session s) {
        requireDuty();
        var members=identity.members(s,null);
        var allowed=members.stream().map(Member::memberId).collect(java.util.stream.Collectors.toSet());
        return db.queryForList("select member_id,enabled,starts_at,ends_at from identity_duty where tenant_id=? order by member_id",s.tenantId())
            .stream().filter(r->allowed.contains(r.get("member_id"))).map(r->Map.<String,Object>of(
                "memberId",r.get("member_id"),"enabled",((Number)r.get("enabled")).intValue()==1,
                "startsAt",r.get("starts_at"),"endsAt",r.get("ends_at"))).toList();
    }
    public record SchoolAdminInput(String tenantId,String memberId) {}
    void lockSchool(Session s,SchoolAdminInput body) {
        identity.requirePlatform(s);
        valid(body!=null && text(body.tenantId()) && text(body.memberId()));
        if(!identity.tenantReady(body.tenantId())) throw IdentityService.denied();
        // The first administrator reservation is a stable per-school lock row.
        var guard=db.queryForList("select member_id from identity_member where tenant_id=? and opening_id is not null for update",
            String.class,body.tenantId());
        if(guard.isEmpty()) throw IdentityService.denied();
    }
    @Transactional
    public Object schoolAdmin(Session s,SchoolAdminInput body,boolean grant) {
        lockSchool(s,body);
        var rows=db.query("select account_id,campus_id,department_id from identity_member where tenant_id=? and member_id=? and state='ACTIVE'",
            (r,n)->new String[]{r.getString(1),r.getString(2),r.getString(3)},body.tenantId(),body.memberId());
        if(rows.isEmpty()) throw IdentityService.missing();
        var target=rows.getFirst();
        int count=db.queryForObject("select count(*) from identity_grant where member_id=? and role_name='SCHOOL_ADMIN'",
            Integer.class,body.memberId());
        if(grant && count==0) {
            db.update("insert into identity_grant(grant_id,member_id,role_name,campus_id,department_id) values(?,?,'SCHOOL_ADMIN',?,?)",
                IdentityService.id(),body.memberId(),target[1],target[2]);
        } else if(!grant && count>0) {
            int schoolWide=db.queryForObject("select count(*) from identity_grant g join identity_member m on m.member_id=g.member_id where m.tenant_id=? and m.state='ACTIVE' and g.role_name='SCHOOL_ADMIN' and g.campus_id is null and g.department_id is null",
                Integer.class,body.tenantId());
            boolean wide=db.queryForObject("select count(*) from identity_grant where member_id=? and role_name='SCHOOL_ADMIN' and campus_id is null and department_id is null",
                Integer.class,body.memberId())>0;
            if(wide && schoolWide<=1) throw new ResponseStatusException(HttpStatus.CONFLICT);
            db.update("delete from identity_grant where member_id=? and role_name='SCHOOL_ADMIN'",body.memberId());
            invalidate(target[0],body.tenantId());
        }
        return Map.of("updated",true);
    }
}
