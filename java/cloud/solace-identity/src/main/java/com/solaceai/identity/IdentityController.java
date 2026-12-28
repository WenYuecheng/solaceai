package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.*;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;
import java.time.Duration;
import java.util.List;

@RestController
@RequestMapping("/api/v2/identity")
public class IdentityController {
    private static final String COOKIE="solace_scope";
    private final IdentityService service;
    private final TenantReadiness tenant;
    private final IdentityAdministration admin;
    private final AccountCredentials credentials;
    private final CodeSecurity codes;
    private final String origin;
    private final boolean secure;
    public IdentityController(IdentityService service,TenantReadiness tenant,IdentityAdministration admin,AccountCredentials credentials,CodeSecurity codes,
        @Value("${solace.identity.origin}") String origin,@Value("${solace.identity.cookie-secure}") boolean secure) {
        this.service=service;this.tenant=tenant;this.admin=admin;this.credentials=credentials;this.codes=codes;this.origin=origin;this.secure=secure;
    }
    private Session scoped(String token,String expected) {
        Session s=service.session(token);
        if(s.tenantId()==null || !s.tenantId().equals(expected)) throw IdentityService.denied();
        return s;
    }
    private void currentScope(String token,String expected) {
        if(token==null) return;
        Session s=service.session(token);
        if(s.tenantId()!=null && !s.tenantId().equals(expected)) throw IdentityService.denied();
    }
    private void sameOrigin(String supplied) {
        if (!origin.equals(supplied)) throw IdentityService.denied();
    }
    private ResponseEntity<?> response(IdentityService.LoginResult result) {
        return ResponseEntity.ok().header(HttpHeaders.SET_COOKIE,cookie(result.token(),3600).toString()).body(result.session());
    }
    private ResponseCookie cookie(String value,long age) {
        return ResponseCookie.from(COOKIE,value).httpOnly(true).secure(secure).sameSite("Strict")
            .path("/").maxAge(Duration.ofSeconds(age)).build();
    }
    @PostMapping("/login")
    public ResponseEntity<?> login(@RequestHeader(name="Origin",required=false) String origin,@RequestBody Login body) {
        sameOrigin(origin);
        String subject=body==null || body.username()==null ? "" : body.username().strip().toLowerCase(java.util.Locale.ROOT);
        long window=codes.budget("password-login",subject,10,900);
        var result=service.login(body);
        codes.releaseSuccessfulLogin(subject,window);
        return response(result);
    }
    @GetMapping("/session")
    public Session session(@CookieValue(name=COOKIE,required=false) String token) { return service.accountSession(token); }
    @PostMapping("/switch")
    public ResponseEntity<?> switchTenant(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody Switch body) {
        sameOrigin(origin); currentScope(token,expected); return response(service.switchTenant(token,body.tenantId()));
    }
    @PostMapping("/logout")
    public ResponseEntity<?> logout(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token) {
        sameOrigin(origin); if(token!=null) { Session s=service.accountSession(token); if(s.tenantId()!=null && !s.tenantId().equals(expected)) throw IdentityService.denied(); } service.logout(token);
        return ResponseEntity.noContent().header(HttpHeaders.SET_COOKIE,cookie("",0).toString()).build();
    }
    public record CodeInput(String email,String purpose) {}
    public record EmailLogin(String email,String code,String tenantId) {}
    public record BindCode(String email,String currentPassword) {}
    public record Bind(String email,String currentPassword,String code) {}
    public record Password(String currentPassword,String password,String confirmPassword) {}
    public record Setup(String username,String password,String confirmPassword) {}
    private Session accountScope(String token,String expected,boolean setupAllowed) {
        Session s=setupAllowed?service.accountSession(token):service.session(token);
        if(s.tenantId()!=null && !s.tenantId().equals(expected)) throw IdentityService.denied();
        return s;
    }
    @GetMapping("/profile")
    public ResponseEntity<?> profile(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token) {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).body(credentials.profile(accountScope(token,expected,true)));
    }
    @PostMapping("/code")
    public Object code(@RequestHeader(name="Origin",required=false) String origin,@RequestBody CodeInput body) {
        sameOrigin(origin);
        if(body==null || (body.purpose()!=null && !"login".equals(body.purpose()))) throw CodeSecurity.invalid();
        return credentials.sendLogin(body.email());
    }
    @PostMapping("/email-login")
    public ResponseEntity<?> emailLogin(@RequestHeader(name="Origin",required=false) String origin,@RequestBody EmailLogin body) {
        sameOrigin(origin);
        if(body==null) throw CodeSecurity.invalid();
        return response(credentials.emailLogin(body.email(),body.code(),body.tenantId()));
    }
    @PostMapping("/email/code")
    public Object bindCode(@RequestHeader(name="Origin",required=false) String origin,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody BindCode body) {
        sameOrigin(origin); if(body==null) throw CodeSecurity.invalid();
        return credentials.sendBind(accountScope(token,expected,false),body.email(),body.currentPassword());
    }
    @PostMapping("/email")
    public Object bind(@RequestHeader(name="Origin",required=false) String origin,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody Bind body) {
        sameOrigin(origin); if(body==null) throw CodeSecurity.invalid();
        return credentials.bind(accountScope(token,expected,false),body.email(),body.currentPassword(),body.code());
    }
    private ResponseEntity<?> credentialResponse(IdentityService.LoginResult result) {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).header(HttpHeaders.SET_COOKIE,cookie(result.token(),3600).toString())
            .body(credentials.profile(result.session()));
    }
    @PostMapping("/password")
    public ResponseEntity<?> password(@RequestHeader(name="Origin",required=false) String origin,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody Password body) {
        sameOrigin(origin); if(body==null) throw CodeSecurity.invalid();
        return credentialResponse(credentials.changePassword(accountScope(token,expected,false),body.currentPassword(),body.password(),body.confirmPassword()));
    }
    @PostMapping("/setup")
    public ResponseEntity<?> setup(@RequestHeader(name="Origin",required=false) String origin,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody Setup body) {
        sameOrigin(origin); if(body==null) throw CodeSecurity.invalid();
        return credentialResponse(credentials.setup(accountScope(token,expected,true),body.username(),body.password(),body.confirmPassword()));
    }
    @GetMapping("/members")
    public List<Member> members(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@CookieValue(name=COOKIE,required=false) String token) {
        return service.members(scoped(token,expected),null);
    }
    @GetMapping("/members/export")
    public List<Member> export(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@CookieValue(name=COOKIE,required=false) String token) {
        return service.members(scoped(token,expected),null);
    }
    @GetMapping("/members/{id}")
    public Member member(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@CookieValue(name=COOKIE,required=false) String token,@PathVariable String id) {
        return service.member(scoped(token,expected),id);
    }
    @PostMapping("/onboard")
    public Object onboard(@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody Onboard body) {
        sameOrigin(origin);service.requirePlatform(service.session(token));
        if(body==null || body.openingId()==null || body.tenantId()==null || body.accountId()==null
            || body.schoolCode()==null || body.schoolName()==null) throw new org.springframework.web.server.ResponseStatusException(HttpStatus.BAD_REQUEST);
        return tenant.onboard(body);
    }
    @PostMapping("/accounts")
    public Object account(@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.AccountInput body) {
        sameOrigin(origin);return admin.account(service.session(token),body);
    }
    @PostMapping("/members")
    public Member createMember(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.MemberInput body) {
        sameOrigin(origin);return admin.create(scoped(token,expected),body);
    }
    @DeleteMapping("/members/{id}")
    public ResponseEntity<?> revoke(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@PathVariable String id) {
        sameOrigin(origin);admin.revoke(scoped(token,expected),id);return ResponseEntity.noContent().build();
    }
    @PutMapping("/members/{id}/roles")
    public Member roles(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@PathVariable String id,
        @RequestBody IdentityAdministration.RolesInput body) {
        sameOrigin(origin);return admin.roles(scoped(token,expected),id,body);
    }
    @PostMapping("/campuses")
    public Object campus(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.CampusInput body) {
        sameOrigin(origin);return admin.campus(scoped(token,expected),body);
    }
    @PostMapping("/departments")
    public Object department(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.DepartmentInput body) {
        sameOrigin(origin);return admin.department(scoped(token,expected),body);
    }
    @GetMapping("/duty")
    public List<java.util.Map<String,Object>> duties(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @CookieValue(name=COOKIE,required=false) String token) {
        return admin.duties(scoped(token,expected));
    }
    @PutMapping("/duty")
    public Object duty(@RequestHeader(name="X-Scope-Expected-Tenant",required=false) String expected,
        @RequestHeader(name="Origin",required=false) String origin,@CookieValue(name=COOKIE,required=false) String token,
        @RequestBody IdentityAdministration.DutyInput body) {
        sameOrigin(origin);return admin.duty(scoped(token,expected),body);
    }
    @PostMapping("/school-admins/grant")
    public Object grantSchoolAdmin(@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.SchoolAdminInput body) {
        sameOrigin(origin);return admin.schoolAdmin(service.session(token),body,true);
    }
    @PostMapping("/school-admins/revoke")
    public Object revokeSchoolAdmin(@RequestHeader(name="Origin",required=false) String origin,
        @CookieValue(name=COOKIE,required=false) String token,@RequestBody IdentityAdministration.SchoolAdminInput body) {
        sameOrigin(origin);return admin.schoolAdmin(service.session(token),body,false);
    }
}
