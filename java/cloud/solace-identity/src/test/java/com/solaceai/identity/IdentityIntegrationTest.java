package com.solaceai.identity;

import com.solaceai.api.identity.IdentityContracts.*;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import java.net.URI;
import java.net.http.*;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

@org.springframework.test.context.ActiveProfiles("test")
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT, properties = {
    "spring.datasource.url=jdbc:h2:mem:identitytest;MODE=MySQL;DATABASE_TO_LOWER=TRUE;DB_CLOSE_DELAY=-1",
    "solace.identity.origin=http://localhost:5173", "solace.identity.cookie-secure=false",
    "solace.p3-enabled=true", "solace.p4-enabled=true", "solace.internal-secret=synthetic-test-only", "SOLACE_INTERNAL_SECRET=synthetic-test-only", "spring.cloud.config.enabled=false", "spring.cloud.consul.enabled=false"
})
class IdentityIntegrationTest {
    @LocalServerPort int port;
    @Autowired JdbcTemplate db;
    @MockitoBean TenantReadiness readiness;
    final HttpClient http = HttpClient.newHttpClient();
    final Map<String,String> scopes=new java.util.concurrent.ConcurrentHashMap<>();
    HttpResponse<String> call(String method, String path, String body, String cookie, String origin) throws Exception {
        var b = HttpRequest.newBuilder(URI.create("http://localhost:" + port + "/api/v2/identity/" + path));
        if (cookie != null) {
            b.header("Cookie", cookie);
            if(scopes.containsKey(cookie)) b.header("X-Scope-Expected-Tenant",scopes.get(cookie));
        }
        if (origin != null) b.header("Origin", origin);
        if (body != null) b.header("Content-Type", "application/json");
        var response=http.send(b.method(method, body == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
        if(response.statusCode()==200 && (path.equals("login") || path.equals("switch")) && body!=null) {
            int key=body.indexOf("tenantId");
            if(key>=0) {
                int start=body.indexOf('"',body.indexOf(':',key))+1;
                int end=body.indexOf('"',start);
                String tenant=body.substring(start,end);
                response.headers().firstValue("set-cookie").ifPresent(c->scopes.put(c.split(";")[0],tenant));
            }
        }
        return response;
    }
    @Test void loginSwitchRevocationAndDeniedReads() throws Exception {
        when(readiness.ready(anyString())).thenReturn(true);
        String hash = new BCryptPasswordEncoder().encode("synthetic-password");
        db.update("INSERT INTO identity_account(account_id, username, password_hash, state) VALUES(?,?,?,?)", "a1","synthetic",hash,"ACTIVE");
        for (String tenant : new String[]{"s1","s2"}) {
            db.update("INSERT INTO identity_campus(tenant_id,campus_id,name) VALUES(?,?,?)",tenant,"c","Campus");
            db.update("INSERT INTO identity_department(tenant_id,department_id,campus_id,name) VALUES(?,?,?,?)",tenant,"d","c","Department");
            db.update("INSERT INTO identity_member(member_id,tenant_id,account_id,number,campus_id,department_id,state) VALUES(?,?,?,?,?,?,?)",tenant+"m",tenant,"a1","same","c","d","ACTIVE");
            db.update("INSERT INTO identity_grant(grant_id,member_id,role_name) VALUES(?,?,?)",tenant+"g",tenant+"m","SCHOOL_ADMIN");
        }
        var denied = call("POST","login","{\"username\":\"synthetic\",\"password\":\"synthetic-password\",\"tenantId\":\"s1\"}",null,"https://evil.invalid");
        assertEquals(403,denied.statusCode());
        var login = call("POST","login","{\"username\":\"synthetic\",\"password\":\"synthetic-password\",\"tenantId\":\"s1\"}",null,"http://localhost:5173");
        assertEquals(200,login.statusCode(),login.body());
        String cookie = login.headers().firstValue("set-cookie").orElseThrow().split(";")[0];
        assertTrue(login.headers().firstValue("set-cookie").orElseThrow().contains("HttpOnly"));
        assertEquals(200,call("GET","members",null,cookie,null).statusCode());
        scopes.put(cookie,"s2");
        assertEquals(403,call("GET","members/export",null,cookie,null).statusCode());
        assertEquals(403,call("POST","switch","{\"tenantId\":\"s2\"}",cookie,"http://localhost:5173").statusCode());
        assertEquals(403,call("POST","logout","{}",cookie,"http://localhost:5173").statusCode());
        scopes.put(cookie,"s1");
        var switched = call("POST","switch","{\"tenantId\":\"s2\"}",cookie,"http://localhost:5173");
        assertEquals(200,switched.statusCode(),switched.body());
        assertEquals(401,call("GET","members/s1m",null,cookie,null).statusCode());
        String next = switched.headers().firstValue("set-cookie").orElseThrow().split(";")[0];
        assertEquals(404,call("GET","members/s1m",null,next,null).statusCode());
        db.update("UPDATE identity_member SET state='REVOKED' WHERE member_id='s2m'");
        int before = db.queryForObject("SELECT COUNT(*) FROM identity_session",Integer.class);
        assertEquals(401,call("GET","members/export",null,next,null).statusCode());
        assertEquals(before,db.queryForObject("SELECT COUNT(*) FROM identity_session",Integer.class));
        assertEquals(401,call("GET","session",null,"solace_scope=forged",null).statusCode());
    }

    String login(String username,String tenant) throws Exception {
        var response=call("POST","login","{\"username\":\""+username+"\",\"password\":\"synthetic-password\",\"tenantId\":\""+tenant+"\"}",null,"http://localhost:5173");
        assertEquals(200,response.statusCode(),response.body());
        return response.headers().firstValue("set-cookie").orElseThrow().split(";")[0];
    }
    @Test void scopedQueriesAndRevocation() throws Exception {
        when(readiness.ready(anyString())).thenReturn(true);
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        for(String account:new String[]{"sc-admin","sc-student","sc-other","sc-counselor"})
            db.update("insert into identity_account(account_id,username,password_hash,state) values(?,?,?,'ACTIVE')",account,account,hash);
        for(String campus:new String[]{"c1","c2"}) {
            db.update("insert into identity_campus(tenant_id,campus_id,name) values('scope',?,?)",campus,campus);
            db.update("insert into identity_department(tenant_id,department_id,campus_id,name) values('scope',?,?,?)","d"+campus,campus,campus);
        }
        String[][] members={{"m-admin","sc-admin","c1","SCHOOL_ADMIN"},{"m-student","sc-student","c1","STUDENT"},
            {"m-other","sc-other","c2","STUDENT"},{"m-counselor","sc-counselor","c1","COUNSELOR"}};
        for(var m:members) {
            db.update("insert into identity_member(member_id,tenant_id,account_id,number,campus_id,department_id,state) values(?,'scope',?,?,?,?,'ACTIVE')",
                m[0],m[1],m[0],m[2],"d"+m[2]);
            db.update("insert into identity_grant(grant_id,member_id,role_name,campus_id,department_id,assignee_id) values(?,?,?,?,?,?)",
                "g"+m[0],m[0],m[3],m[2],"d"+m[2],m[3].equals("COUNSELOR")?m[0]:null);
        }
        String admin=login("sc-admin","scope"), counselor=login("sc-counselor","scope");
        var list=call("GET","members/export",null,admin,null);
        assertEquals(200,list.statusCode());
        assertTrue(list.body().contains("m-student")); assertFalse(list.body().contains("m-other"));
        assertEquals(404,call("GET","members/m-other",null,admin,null).statusCode());
        assertEquals(403,call("GET","members",null,counselor,null).statusCode());
        int count=db.queryForObject("select count(*) from identity_grant",Integer.class);
        assertEquals(403,call("PUT","members/m-student/roles","{\"roles\":[\"SCHOOL_ADMIN\"]}",admin,"http://localhost:5173").statusCode());
        assertEquals(count,db.queryForObject("select count(*) from identity_grant",Integer.class));
        db.update("insert into identity_campus(tenant_id,campus_id,name) values('scope-other','c1','c1')");
        db.update("insert into identity_member(member_id,tenant_id,account_id,number,campus_id,state) values('other-student','scope-other','sc-student','S001','c1','ACTIVE')");
        db.update("insert into identity_grant(grant_id,member_id,role_name) values('other-student-grant','other-student','STUDENT')");
        String student=login("sc-student","scope"), other=login("sc-student","scope-other");
        assertEquals(204,call("DELETE","members/m-student",null,admin,"http://localhost:5173").statusCode());
        assertEquals(401,call("GET","session",null,student,null).statusCode());
        assertEquals(200,call("GET","session",null,other,null).statusCode());
        db.update("update identity_member set state='ACTIVE' where member_id='m-student'");
        assertEquals(401,call("GET","session",null,student,null).statusCode());
        assertEquals(401,call("GET","session",null,"solace_scope=forged",null).statusCode());
    }
    HttpResponse<String> internal(String path,String body,String secret) throws Exception {
        var b=HttpRequest.newBuilder(URI.create("http://localhost:"+port+"/internal/tcc/"+path))
            .header("Content-Type","application/json").header("X-Solace-Xid","synthetic-xid")
            .header("X-Solace-BranchId","123");
        if(secret!=null) b.header("X-Solace-Internal-Secret",secret);
        return http.send(b.POST(HttpRequest.BodyPublishers.ofString(body)).build(),HttpResponse.BodyHandlers.ofString());
    }
    @Test void tccFencesAndReadiness() throws Exception {
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        db.update("insert into identity_account(account_id,username,password_hash,state) values('tcc-account','tcc-user',?,'ACTIVE')",hash);
        String body="{\"openingId\":\"open-tcc\",\"tenantId\":\"tcc-school\",\"accountId\":\"tcc-account\",\"branch\":\"identity\",\"schoolCode\":\"tcc-code\",\"schoolName\":\"Synthetic\"}";
        assertEquals(403,internal("try",body,null).statusCode());
        assertTrue(internal("try",body,"synthetic-test-only").body().contains("\"accepted\":true"));
        assertTrue(internal("try",body,"synthetic-test-only").body().contains("\"accepted\":true"));
        assertTrue(internal("confirm",body,"synthetic-test-only").body().contains("\"accepted\":true"));
        assertTrue(internal("confirm",body,"synthetic-test-only").body().contains("\"accepted\":true"));
        when(readiness.ready("tcc-school")).thenReturn(false);
        assertEquals(401,call("POST","login","{\"username\":\"tcc-user\",\"password\":\"synthetic-password\",\"tenantId\":\"tcc-school\"}",null,"http://localhost:5173").statusCode());
        when(readiness.ready("tcc-school")).thenReturn(true);
        assertNotNull(login("tcc-user","tcc-school"));
        String cancelled=body.replace("open-tcc","open-cancel").replace("tcc-school","cancel-school");
        assertTrue(internal("cancel",cancelled,"synthetic-test-only").body().contains("\"accepted\":true"));
        assertTrue(internal("try",cancelled,"synthetic-test-only").body().contains("\"accepted\":false"));
    }

    @Test void platformAndSchoolAdministration() throws Exception {
        when(readiness.ready(anyString())).thenReturn(true);
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        db.update("insert into identity_account(account_id,username,password_hash,state) values('p-account','p-user',?,'ACTIVE')",hash);
        db.update("insert into identity_platform_role(account_id) values('p-account')");
        db.update("insert into identity_account(account_id,username,password_hash,state) values('first-account','first-user',?,'ACTIVE')",hash);
        var p=call("POST","login","{\"username\":\"p-user\",\"password\":\"synthetic-password\"}",null,"http://localhost:5173");
        assertEquals(200,p.statusCode(),p.body());
        String platform=p.headers().firstValue("set-cookie").orElseThrow().split(";")[0];
        assertEquals(403,call("GET","members",null,platform,null).statusCode());
        var created=call("POST","accounts","{\"username\":\"new-synthetic\",\"password\":\"Synthetic-password-123\"}",platform,"http://localhost:5173");
        assertEquals(200,created.statusCode(),created.body());
        assertEquals(409,call("POST","accounts","{\"username\":\"new-synthetic\",\"password\":\"Synthetic-password-123\"}",platform,"http://localhost:5173").statusCode());
        String command="{\"openingId\":\"platform-opening\",\"tenantId\":\"platform-school\",\"accountId\":\"first-account\",\"branch\":\"identity\",\"schoolCode\":\"platform-code\",\"schoolName\":\"Synthetic\"}";
        assertTrue(internal("try",command,"synthetic-test-only").body().contains("\"accepted\":true"));
        assertTrue(internal("confirm",command,"synthetic-test-only").body().contains("\"accepted\":true"));
        String member=db.queryForObject("select member_id from identity_member where opening_id='platform-opening'",String.class);
        String target="{\"tenantId\":\"platform-school\",\"memberId\":\""+member+"\"}";
        assertEquals(409,call("POST","school-admins/revoke",target,platform,"http://localhost:5173").statusCode());
        String first=login("first-user","platform-school");
        assertEquals(403,call("POST","school-admins/grant",target,first,"http://localhost:5173").statusCode());
        assertEquals(403,call("POST","accounts","{\"username\":\"bad\",\"password\":\"Synthetic-password-123\"}",first,"http://localhost:5173").statusCode());
        assertEquals(200,call("GET","members",null,first,null).statusCode());
    }
    @Test void internalVerificationRequiresMatchingScope() throws Exception {
        when(readiness.ready(anyString())).thenReturn(true);
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        db.update("insert into identity_account(account_id,username,password_hash,state) values('v-account','v-user',?,'ACTIVE')",hash);
        db.update("insert into identity_member(member_id,tenant_id,account_id,number,state) values('v-member','v-school','v-account','V1','ACTIVE')");
        db.update("insert into identity_grant(grant_id,member_id,role_name) values('v-grant','v-member','STUDENT')");
        String cookie=login("v-user","v-school");
        String token=cookie.substring(cookie.indexOf('=')+1);
        for(String scope:new String[]{"","wrong","v-school"}) {
            var builder=HttpRequest.newBuilder(URI.create("http://localhost:"+port+"/internal/session/verify"))
                .header("Content-Type","application/json").header("X-Solace-Internal-Secret","synthetic-test-only");
            if(!scope.isEmpty()) builder.header("X-Scope-Expected-Tenant",scope);
            var response=http.send(builder.POST(HttpRequest.BodyPublishers.ofString("{\"token\":\""+token+"\"}")).build(),HttpResponse.BodyHandlers.ofString());
            assertEquals(scope.equals("v-school")?200:403,response.statusCode(),response.body());
        }
    }
    HttpResponse<String> dutyLookup(String tenant,String campus,String department,boolean secret) throws Exception {
        var b=HttpRequest.newBuilder(URI.create("http://localhost:"+port+"/internal/duty/recipients?tenant="+tenant+"&campus="+campus+"&department="+department));
        if(secret) b.header("X-Solace-Internal-Secret","synthetic-test-only");
        return http.send(b.GET().build(),HttpResponse.BodyHandlers.ofString());
    }
    @Test void dutyRechecksTenantCampusRoleAndRevocation() throws Exception {
        when(readiness.ready(anyString())).thenReturn(true);
        String hash=new BCryptPasswordEncoder().encode("synthetic-password");
        for(String account:new String[]{"dt-admin","dt-counselor"})
            db.update("insert into identity_account(account_id,username,password_hash,state) values(?,?,?,'ACTIVE')",account,account,hash);
        db.update("insert into identity_campus(tenant_id,campus_id,name) values('duty-school','camp','Campus')");
        db.update("insert into identity_department(tenant_id,department_id,campus_id,name) values('duty-school','dept','camp','Department')");
        for(String[] m:new String[][]{{"dt-admin","SCHOOL_ADMIN"},{"dt-counselor","COUNSELOR"}}) {
            db.update("insert into identity_member(member_id,tenant_id,account_id,number,campus_id,department_id,state) values(?,'duty-school',?,?,'camp','dept','ACTIVE')",m[0],m[0],m[0]);
            db.update("insert into identity_grant(grant_id,member_id,role_name,campus_id,department_id,assignee_id) values(?,?,?,'camp','dept',?)",m[0],m[0],m[1],m[0]);
        }
        String admin=login("dt-admin","duty-school");
        var body="{\"memberId\":\"dt-counselor\",\"enabled\":true,\"startsAt\":0,\"endsAt\":4102444800000}";
        assertEquals(200,call("PUT","duty",body,admin,"http://localhost:5173").statusCode());
        assertEquals(403,dutyLookup("duty-school","camp","dept",false).statusCode());
        assertEquals("[\"dt-counselor\"]",dutyLookup("duty-school","camp","dept",true).body());
        assertEquals("[]",dutyLookup("other-school","camp","dept",true).body());
        assertEquals("[]",dutyLookup("duty-school","other","dept",true).body());
        assertEquals("[]",dutyLookup("duty-school","camp","other",true).body());
        db.update("delete from identity_grant where member_id='dt-counselor'");
        assertEquals("[]",dutyLookup("duty-school","camp","dept",true).body());
        db.update("insert into identity_grant(grant_id,member_id,role_name,campus_id,department_id,assignee_id) values('dt-new','dt-counselor','COUNSELOR','camp','dept','dt-counselor')");
        db.update("update identity_member set state='REVOKED' where member_id='dt-counselor'");
        assertEquals("[]",dutyLookup("duty-school","camp","dept",true).body());
    }

}
