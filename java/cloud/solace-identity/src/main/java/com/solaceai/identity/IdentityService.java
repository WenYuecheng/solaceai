package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.*;
import com.solaceai.api.identity.ResourcePolicy.*;
import com.solaceai.api.identity.ResourcePolicy;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.*;

@Service
public class IdentityService {
    final JdbcTemplate db;
    final TenantReadiness tenants;
    final BCryptPasswordEncoder passwords = new BCryptPasswordEncoder();
    final SecureRandom random = new SecureRandom();
    final String dummyHash=passwords.encode(UUID.randomUUID().toString());
    public IdentityService(JdbcTemplate db, TenantReadiness tenants) { this.db=db; this.tenants=tenants; }
    static ResponseStatusException denied() { return new ResponseStatusException(HttpStatus.FORBIDDEN); }
    static ResponseStatusException unauth() { return new ResponseStatusException(HttpStatus.UNAUTHORIZED); }
    static ResponseStatusException missing() { return new ResponseStatusException(HttpStatus.NOT_FOUND); }
    static String id() { return UUID.randomUUID().toString(); }
    static String hash(String token) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(token.getBytes(StandardCharsets.UTF_8))); }
        catch (Exception e) { throw new IllegalStateException(e); }
    }
    record Stored(String account, String tenant, long expires,String method) {}
    record Membership(String member, String campus, String department) {}
    List<Grant> grants(String member) {
        return db.query("select role_name,campus_id,department_id,assignee_id from identity_grant where member_id=?",
            (r,n)->new Grant(r.getString(1),r.getString(2),r.getString(3),r.getString(4)),member);
    }
    boolean platform(String account) {
        return db.queryForObject("select count(*) from identity_platform_role where account_id=?",Integer.class,account)>0;
    }
    Session resolve(String account, String tenant) {
        if (db.queryForObject("select count(*) from identity_account where account_id=? and state='ACTIVE'",Integer.class,account)==0) throw unauth();
        var schools = db.queryForList("select tenant_id from identity_member where account_id=? and state='ACTIVE' order by tenant_id",String.class,account)
            .stream().filter(tenants::ready).toList();
        if (tenant == null) {
            var roles = platform(account) ? List.of(new Grant("PLATFORM_ADMIN",null,null,null)) : List.<Grant>of();
            return new Session(account,null,null,roles,schools);
        }
        if (!schools.contains(tenant)) throw unauth();
        var members = db.query("select member_id,campus_id,department_id from identity_member where account_id=? and tenant_id=? and state='ACTIVE'",
            (r,n)->new Membership(r.getString(1),r.getString(2),r.getString(3)),account,tenant);
        if (members.size()!=1) throw unauth();
        var member=members.getFirst();
        return new Session(account,tenant,member.member(),grants(member.member()),schools);
    }
    Session accountSession(String token) {
        if (token==null || token.length()>200) throw unauth();
        var rows=db.query("select account_id,tenant_id,expires_at,auth_method from identity_session where token_hash=?",
            (r,n)->new Stored(r.getString(1),r.getString(2),r.getLong(3),r.getString(4)),hash(token));
        if (rows.isEmpty() || rows.getFirst().expires()<Instant.now().getEpochSecond()) throw unauth();
        var s=rows.getFirst();
        if(!"PASSWORD".equals(s.method()) && !("CODE".equals(s.method()) && studentEligible(s.account()))) throw unauth();
        return resolve(s.account(),s.tenant());
    }
    boolean requiresSetup(String account) {
        return Boolean.TRUE.equals(db.queryForObject("select requires_setup from identity_account where account_id=?",Boolean.class,account));
    }
    Session session(String token) {
        Session s=accountSession(token);
        if(requiresSetup(s.accountId())) throw denied();
        return s;
    }
    boolean studentEligible(String id) {
        if(platform(id)) return false;
        var roles=db.queryForList("select g.role_name from identity_member m join identity_grant g on g.member_id=m.member_id where m.account_id=? and m.state='ACTIVE'",String.class,id);
        int members=db.queryForObject("select count(*) from identity_member where account_id=? and state='ACTIVE'",Integer.class,id);
        int students=db.queryForObject("select count(distinct m.member_id) from identity_member m join identity_grant g on g.member_id=m.member_id where m.account_id=? and m.state='ACTIVE' and g.role_name='STUDENT'",Integer.class,id);
        return members>0 && members==students && !roles.isEmpty() && roles.stream().allMatch("STUDENT"::equals);
    }
    String issue(String account,String tenant) { return issue(account,tenant,"PASSWORD"); }
    String issue(String account, String tenant,String method) {
        byte[] bytes=new byte[32]; random.nextBytes(bytes);
        String token=Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
        db.update("insert into identity_session(token_hash,account_id,tenant_id,expires_at,auth_method) values(?,?,?,?,?)",
            hash(token),account,tenant,Instant.now().plusSeconds(3600).getEpochSecond(),method);
        return token;
    }
    record LoginResult(String token, Session session) {}
    @Transactional
    public LoginResult login(Login body) {
        if (body==null || body.username()==null || body.username().length()>254 || body.password()==null || body.password().getBytes(StandardCharsets.UTF_8).length>72) throw unauth();
        var accounts=db.query("select account_id,password_hash from identity_account where (username=? or email=?) and state='ACTIVE'",
            (r,n)->new String[]{r.getString(1),r.getString(2)},body.username().strip(),body.username().strip().toLowerCase(Locale.ROOT));
        boolean valid=passwords.matches(body.password(),accounts.size()==1?accounts.getFirst()[1]:dummyHash);
        if (accounts.size()!=1 || !valid) throw unauth();
        String account=accounts.getFirst()[0], tenant=body.tenantId();
        if(requiresSetup(account)) throw unauth();
        if (tenant==null && !platform(account)) {
            var schools=db.queryForList("select tenant_id from identity_member where account_id=? and state='ACTIVE'",String.class,account)
                .stream().filter(tenants::ready).toList();
            if (schools.isEmpty()) throw unauth();
            if (schools.size()==1) tenant=schools.getFirst();
        }
        Session s=resolve(account,tenant);
        return new LoginResult(issue(account,tenant),s);
    }
    @Transactional
    public LoginResult switchTenant(String token,String tenant) {
        if(token==null || token.length()>200) throw unauth();
        var locked=db.queryForList("select token_hash from identity_session where token_hash=? for update",String.class,hash(token));
        if(locked.isEmpty()) throw unauth();
        Session old=session(token);
        if (tenant==null || tenant.isBlank()) throw denied();
        Session next=resolve(old.accountId(),tenant);
        String method=db.queryForObject("select auth_method from identity_session where token_hash=?",String.class,hash(token));
        if(db.update("delete from identity_session where token_hash=?",hash(token))!=1) throw unauth();
        return new LoginResult(issue(old.accountId(),tenant,method),next);
    }
    public void logout(String token) {
        if (token!=null && token.length()<=200) db.update("delete from identity_session where token_hash=?",hash(token));
    }
    public boolean tenantReady(String tenant) { return tenants.ready(tenant); }
    public void requirePlatform(Session s) {
        if (s.tenantId()!=null || s.roles().stream().noneMatch(g->g.role().equals("PLATFORM_ADMIN"))) throw denied();
    }
    public List<Member> members(Session s, String memberId) {
        if (s.tenantId()==null) throw denied();
        var admin=s.roles().stream().filter(g->g.role().equals("SCHOOL_ADMIN")).toList();
        if (admin.isEmpty()) throw denied();
        StringBuilder sql=new StringBuilder("select member_id,account_id,number,campus_id,department_id from identity_member where tenant_id=? and state='ACTIVE' and (");
        List<Object> args=new ArrayList<>(); args.add(s.tenantId());
        for (int i=0;i<admin.size();i++) {
            if(i>0) sql.append(" or ");
            var g=admin.get(i);
            sql.append("(1=1");
            if(g.campusId()!=null) {sql.append(" and campus_id=?");args.add(g.campusId());}
            if(g.departmentId()!=null) {sql.append(" and department_id=?");args.add(g.departmentId());}
            sql.append(")");
        }
        sql.append(")");
        if(memberId!=null) {sql.append(" and member_id=?");args.add(memberId);}
        sql.append(" order by member_id");
        var result=db.query(sql.toString(),(r,n)->new Member(r.getString(1),r.getString(2),r.getString(3),r.getString(4),r.getString(5),List.of()),args.toArray());
        return result.stream().map(m->new Member(m.memberId(),m.accountId(),m.number(),m.campusId(),m.departmentId(),grants(m.memberId()))).toList();
    }
    public Member member(Session s,String id) {
        var rows=members(s,id); if(rows.isEmpty()) throw missing(); return rows.getFirst();
    }
}
