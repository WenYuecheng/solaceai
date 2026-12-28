package com.solaceai.identity;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import java.net.URI;
import java.net.http.*;
import java.util.concurrent.atomic.AtomicReference;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

@ActiveProfiles("test")
@SpringBootTest(webEnvironment=SpringBootTest.WebEnvironment.RANDOM_PORT,properties={
    "spring.datasource.url=jdbc:h2:mem:credentials;MODE=MySQL;DATABASE_TO_LOWER=TRUE;DB_CLOSE_DELAY=-1",
    "solace.identity.origin=http://localhost:5173","solace.identity.cookie-secure=false",
    "SOLACE_INTERNAL_SECRET=synthetic-test-only","spring.cloud.config.enabled=false","spring.cloud.consul.enabled=false"
})
class CredentialIntegrationTest {
    @LocalServerPort int port;
    @Autowired JdbcTemplate db;
    @MockitoBean TenantReadiness readiness;
    @MockitoBean CodeDelivery delivery;
    final HttpClient client=HttpClient.newHttpClient();
    final AtomicReference<String> delivered=new AtomicReference<>();
    HttpResponse<String> call(String method,String path,String body,String cookie,String tenant,String origin) throws Exception {
        var b=HttpRequest.newBuilder(URI.create("http://localhost:"+port+"/api/v2/identity/"+path));
        if(cookie!=null) b.header("Cookie",cookie);
        if(tenant!=null) b.header("X-Scope-Expected-Tenant",tenant);
        if(origin!=null) b.header("Origin",origin);
        if(body!=null) b.header("Content-Type","application/json");
        return client.send(b.method(method,body==null?HttpRequest.BodyPublishers.noBody():HttpRequest.BodyPublishers.ofString(body)).build(),HttpResponse.BodyHandlers.ofString());
    }
    HttpResponse<String> post(String path,String body,String cookie,String tenant) throws Exception {
        return call("POST",path,body,cookie,tenant,"http://localhost:5173");
    }
    String cookie(HttpResponse<String> r) { assertEquals(200,r.statusCode(),r.body());return r.headers().firstValue("set-cookie").orElseThrow().split(";")[0]; }
    void provision(String id,String email,boolean setup,String role) {
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        db.update("insert into identity_account(account_id,username,password_hash,state,email,requires_setup) values(?,?,?,'ACTIVE',?,?)",id,id,hash,email,setup);
        db.update("insert into identity_member(member_id,tenant_id,account_id,number,state) values(?,'school',?,?,'ACTIVE')",id,id,id);
        db.update("insert into identity_grant(grant_id,member_id,role_name) values(?,?,?)",id,id,role);
    }
    @Test void successfulLoginDoesNotConsumeOrResetFailureBudget() throws Exception {
        when(readiness.ready("school")).thenReturn(true);
        provision("rate-student","rate@example.org",false,"STUDENT");
        String valid="{\"username\":\"rate-student\",\"password\":\"synthetic-password\"}";
        String key=IdentityService.hash("password-login:rate-student");
        assertEquals(401,post("login",valid.replace("synthetic-password","wrong"),null,null).statusCode());
        assertEquals(200,post("login",valid,null,null).statusCode());
        assertEquals(1,db.queryForObject("select attempts from identity_rate where rate_key=?",Integer.class,key));
        db.update("update identity_rate set attempts=10 where rate_key=?",key);
        assertEquals(429,post("login",valid,null,null).statusCode());
    }
    @Test void studentSetupAndReplayProtection() throws Exception {
        when(readiness.ready("school")).thenReturn(true);
        when(delivery.available()).thenReturn(true);
        doAnswer(i->{ delivered.set(i.getArgument(1));return null; }).when(delivery).deliver(anyString(),anyString());
        provision("setup-student","setup@example.org",true,"STUDENT");
        assertEquals(403,call("POST","code","{\"email\":\"setup@example.org\"}",null,null,"https://evil.invalid").statusCode());
        assertEquals(200,post("code","{\"email\":\"SETUP@example.org\",\"purpose\":\"login\"}",null,null).statusCode());
        String code=delivered.get();
        String payload="{\"email\":\"setup@example.org\",\"code\":\""+code+"\",\"tenantId\":\"school\"}";
        String token=cookie(post("email-login",payload,null,null));
        assertEquals(401,post("email-login",payload,null,null).statusCode());
        assertEquals(200,call("GET","session",null,token,"school",null).statusCode());
        assertEquals(403,call("GET","members",null,token,"school",null).statusCode());
        var profile=call("GET","profile",null,token,"school",null);
        assertEquals(200,profile.statusCode()); assertTrue(profile.body().contains("\"requiresSetup\":true"));
        assertEquals(403,call("GET","profile",null,token,"other",null).statusCode());
        String setup="{\"username\":\"new-student\",\"password\":\"new-password-123\",\"confirmPassword\":\"new-password-123\"}";
        String next=cookie(post("setup",setup,token,"school"));
        assertEquals(401,call("GET","profile",null,token,"school",null).statusCode());
        assertEquals(409,post("setup",setup,next,"school").statusCode());
        assertEquals(200,call("GET","session",null,next,"school",null).statusCode());
        String changed="{\"currentPassword\":\"new-password-123\",\"password\":\"changed-password-123\",\"confirmPassword\":\"changed-password-123\"}";
        String finalToken=cookie(post("password",changed,next,"school"));
        assertEquals(401,call("GET","profile",null,next,"school",null).statusCode());
        assertEquals(200,call("GET","profile",null,finalToken,"school",null).statusCode());
    }
    @Test void bindingRequiresPasswordAndPurposeAndCannotCrossAccounts() throws Exception {
        when(readiness.ready("school")).thenReturn(true);
        when(delivery.available()).thenReturn(true);
        doAnswer(i->{ delivered.set(i.getArgument(1));return null; }).when(delivery).deliver(anyString(),anyString());
        provision("bind-student",null,false,"STUDENT");
        provision("bind-other",null,false,"STUDENT");
        String token=cookie(post("login","{\"username\":\"bind-student\",\"password\":\"synthetic-password\",\"tenantId\":\"school\"}",null,null));
        String other=cookie(post("login","{\"username\":\"bind-other\",\"password\":\"synthetic-password\",\"tenantId\":\"school\"}",null,null));
        String send="{\"email\":\"bound@example.org\",\"currentPassword\":\"synthetic-password\"}";
        assertEquals(401,post("email/code",send.replace("synthetic-password","incorrect"),token,"school").statusCode());
        assertEquals(200,post("email/code",send,token,"school").statusCode());
        String bind="{\"email\":\"bound@example.org\",\"currentPassword\":\"synthetic-password\",\"code\":\""+delivered.get()+"\"}";
        assertEquals(401,post("email",bind,other,"school").statusCode());
        assertEquals(401,post("email-login","{\"email\":\"bound@example.org\",\"code\":\""+delivered.get()+"\"}",null,null).statusCode());
        assertEquals(200,post("email",bind,token,"school").statusCode());
        assertEquals(409,post("email/code",send,token,"school").statusCode());
        assertEquals(200,post("login","{\"username\":\"BOUND@example.org\",\"password\":\"synthetic-password\",\"tenantId\":\"school\"}",null,null).statusCode());
    }
    @Test void disabledDeliveryAndStaffCannotUseEmailLogin() throws Exception {
        when(delivery.available()).thenReturn(false);
        assertEquals(503,post("code","{\"email\":\"missing@example.org\"}",null,null).statusCode());
        when(delivery.available()).thenReturn(true);
        provision("staff","staff@example.org",false,"COUNSELOR");
        assertEquals(200,post("code","{\"email\":\"staff@example.org\"}",null,null).statusCode());
        verify(delivery,never()).deliver(eq("staff@example.org"),anyString());
        assertEquals(422,post("code","{\"email\":\"invalid\"}",null,null).statusCode());
    }
    @Test void codeSessionCannotAcquireStaffPrivileges() throws Exception {
        when(readiness.ready("school")).thenReturn(true);
        when(delivery.available()).thenReturn(true);
        doAnswer(i->{ delivered.set(i.getArgument(1));return null; }).when(delivery).deliver(anyString(),anyString());
        provision("promoted","promoted@example.org",false,"STUDENT");
        assertEquals(200,post("code","{\"email\":\"promoted@example.org\"}",null,null).statusCode());
        String token=cookie(post("email-login","{\"email\":\"promoted@example.org\",\"code\":\""+delivered.get()+"\"}",null,null));
        db.update("insert into identity_grant(grant_id,member_id,role_name) values('promotion','promoted','SCHOOL_ADMIN')");
        assertEquals(401,call("GET","session",null,token,"school",null).statusCode());
    }

}
