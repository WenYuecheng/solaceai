package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.Session;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.util.*;

@Service
public class AccountCredentials {
    private final IdentityService identity;
    private final CodeSecurity codes;
    private final org.springframework.jdbc.core.JdbcTemplate db;
    private final TenantReadiness tenants;
    private final org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder passwords=new org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder();
    public AccountCredentials(IdentityService identity,CodeSecurity codes,org.springframework.jdbc.core.JdbcTemplate db,TenantReadiness tenants) {
        this.identity=identity;this.codes=codes;this.db=db;this.tenants=tenants;
    }
    private static ResponseStatusException conflict() { return new ResponseStatusException(HttpStatus.CONFLICT); }
    private record Account(String username,String email,String displayName,boolean setup,String password) {}
    private Account account(String id,boolean lock) {
        var rows=db.query("select username,email,display_name,requires_setup,password_hash from identity_account where account_id=? and state='ACTIVE'"+(lock?" for update":""),
            (r,n)->new Account(r.getString(1),r.getString(2),r.getString(3),r.getBoolean(4),r.getString(5)),id);
        if(rows.size()!=1) throw IdentityService.unauth();
        return rows.getFirst();
    }
    public Map<String,Object> profile(Session s) {
        Account a=account(s.accountId(),false);
        var out=new LinkedHashMap<String,Object>();
        out.put("id",s.accountId());out.put("username",a.username());out.put("email",a.email());
        out.put("displayName",a.displayName()==null?a.username():a.displayName());out.put("requiresSetup",a.setup());
        out.put("roles",s.roles().stream().map(g->Map.of("authority",g.role())).toList());
        return out;
    }
    // Email login is restricted to provisioned student-only accounts, across all schools.
    private String student(String email) {
        var ids=db.queryForList("select account_id from identity_account where email=? and state='ACTIVE'",String.class,email);
        if(ids.size()!=1) return null;
        String id=ids.getFirst();
        return identity.studentEligible(id)?id:null;
    }
    public Map<String,Object> sendLogin(String target) {
        String e=CodeSecurity.email(target);
        codes.budget("send-login",e,6,3600);
        codes.send("login",e,student(e)!=null);
        return Map.of("resendAfter",60,"expiresIn",300);
    }
    public IdentityService.LoginResult emailLogin(String target,String code,String requestedTenant) {
        String e=CodeSecurity.email(target);
        codes.budget("email-login",e,15,900);
        if(!codes.consume("login",e,code)) throw IdentityService.unauth();
        String id=student(e);
        if(id==null) throw IdentityService.unauth();
        var schools=db.queryForList("select tenant_id from identity_member where account_id=? and state='ACTIVE'",String.class,id)
            .stream().filter(tenants::ready).toList();
        if(schools.isEmpty() || (requestedTenant!=null && !schools.contains(requestedTenant))) throw IdentityService.unauth();
        String tenant=requestedTenant!=null?requestedTenant:(schools.size()==1?schools.getFirst():null);
        Session s=identity.resolve(id,tenant);
        return new IdentityService.LoginResult(identity.issue(id,tenant,"CODE"),s);
    }
    private void password(String p,String confirm) {
        if(p==null || p.isBlank() || p.length()<8 || p.getBytes(StandardCharsets.UTF_8).length>72 || !p.equals(confirm)) throw CodeSecurity.invalid();
    }
    private void verify(Account a,String current) {
        if(current==null || current.getBytes(StandardCharsets.UTF_8).length>72 || !passwords.matches(current,a.password())) throw IdentityService.unauth();
    }
    private void binding(Account a,String email,String current) {
        verify(a,current);
        if(a.email()!=null || db.queryForObject("select count(*) from identity_account where email=?",Integer.class,email)>0) throw conflict();
    }
    public Map<String,Object> sendBind(Session s,String target,String current) {
        String e=CodeSecurity.email(target);
        codes.budget("bind-send-account",s.accountId(),6,3600);
        codes.budget("bind-send-email",e,6,3600);
        binding(account(s.accountId(),false),e,current);
        codes.send("bind:"+s.accountId(),e,true);
        return Map.of("resendAfter",60,"expiresIn",300);
    }
    @Transactional
    public Map<String,Object> bind(Session s,String target,String current,String code) {
        String e=CodeSecurity.email(target);
        codes.budget("bind",s.accountId(),10,900);
        binding(account(s.accountId(),false),e,current);
        if(!codes.consume("bind:"+s.accountId(),e,code)) throw IdentityService.unauth();
        return bindLocked(s,e,current);
    }
    private Map<String,Object> bindLocked(Session s,String e,String current) {
        binding(account(s.accountId(),true),e,current);
        try { db.update("update identity_account set email=? where account_id=?",e,s.accountId()); }
        catch(DuplicateKeyException ex) { throw conflict(); }
        return profile(s);
    }
    @Transactional
    public IdentityService.LoginResult setup(Session s,String name,String p,String confirm) {
        codes.budget("setup",s.accountId(),10,900);
        password(p,confirm);
        if(name==null || !name.matches("[A-Za-z0-9_-]{3,64}")) throw CodeSecurity.invalid();
        Account a=account(s.accountId(),true);
        if(!a.setup()) throw conflict();
        try { db.update("update identity_account set username=?,password_hash=?,requires_setup=false,display_name=coalesce(display_name,?) where account_id=?",
            name,passwords.encode(p),name,s.accountId()); }
        catch(DuplicateKeyException e) { throw conflict(); }
        return renew(s);
    }
    @Transactional
    public IdentityService.LoginResult changePassword(Session s,String current,String p,String confirm) {
        codes.budget("change-password",s.accountId(),5,900);
        password(p,confirm);
        Account a=account(s.accountId(),true);
        if(a.setup()) throw IdentityService.denied();
        verify(a,current);
        db.update("update identity_account set password_hash=? where account_id=?",passwords.encode(p),s.accountId());
        return renew(s);
    }
    private IdentityService.LoginResult renew(Session s) {
        db.update("delete from identity_session where account_id=?",s.accountId());
        return new IdentityService.LoginResult(identity.issue(s.accountId(),s.tenantId()),identity.resolve(s.accountId(),s.tenantId()));
    }
}
