package com.solaceai.notify;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;
import jakarta.servlet.http.HttpServletRequest;
import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import java.util.Set;
import tools.jackson.databind.ObjectMapper;

@Component
public class NotifyIdentity {
    private final String url,secret,origin;
    private final boolean enabled;
    private final ObjectMapper json;
    private final org.springframework.cloud.client.loadbalancer.LoadBalancerClient discovery;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    public NotifyIdentity(@Value("${solace.identity-url}") String url,@Value("${solace.internal-secret}") String secret,
            @Value("${solace.p3-enabled:false}") boolean enabled,@Value("${solace.notify.origin:http://127.0.0.1:5173}") String origin,ObjectMapper json,org.springframework.cloud.client.loadbalancer.LoadBalancerClient discovery) {
        this.url=url;this.secret=secret;this.origin=origin;this.enabled=enabled;this.json=json;this.discovery=discovery;
    }
    public Session verify(HttpServletRequest request) {
        if(!enabled) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"P3 is disabled");
        if(!Set.of("GET","HEAD","OPTIONS").contains(request.getMethod()) && !origin.equals(request.getHeader("Origin")))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Origin rejected");
        String tenant=request.getHeader("X-Scope-Expected-Tenant");
        String token=null;
        if(request.getCookies()!=null) for(var cookie:request.getCookies()) if(cookie.getName().equals("solace_scope")) {
            if(token!=null) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED);
            token=cookie.getValue();
        }
        if(token==null || tenant==null || tenant.isBlank() || secret.isBlank()) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED);
        try {
            var body=json.writeValueAsString(java.util.Map.of("token",token));
            String base=url;
            if(base.isBlank()) {
                var instance=discovery.choose("solace-identity");
                if(instance==null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
                base=instance.getUri().toString();
            }
            var req=HttpRequest.newBuilder(URI.create(base+"/internal/session/verify")).timeout(Duration.ofSeconds(4))
                .header("Content-Type","application/json").header(InternalAccess.SECRET_HEADER,secret)
                .header("X-Scope-Expected-Tenant",tenant).POST(HttpRequest.BodyPublishers.ofString(body)).build();
            var response=http.send(req,HttpResponse.BodyHandlers.ofString());
            if(response.statusCode()==401 || response.statusCode()==403) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED);
            if(response.statusCode()!=200) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
            Session session=json.readValue(response.body(),Session.class);
            if(!tenant.equals(session.tenantId()) || session.memberId()==null || session.roles()==null)
                throw new ResponseStatusException(HttpStatus.FORBIDDEN);
            return session;
        } catch(ResponseStatusException e) { throw e; }
        catch(Exception e) { if(e instanceof InterruptedException) Thread.currentThread().interrupt(); throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Identity unavailable"); }
    }
    public com.solaceai.api.identity.IdentityContracts.Member member(HttpServletRequest request,String id) {
        if(!id.matches("[A-Za-z0-9_-]{1,100}")) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        String tenant=request.getHeader("X-Scope-Expected-Tenant");
        String token=null;
        if(request.getCookies()!=null) for(var c:request.getCookies()) if(c.getName().equals("solace_scope")) token=c.getValue();
        if(token==null || tenant==null) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED);
        try {
            String base=url;
            if(base.isBlank()) {
                var instance=discovery.choose("solace-identity");
                if(instance==null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
                base=instance.getUri().toString();
            }
            var req=HttpRequest.newBuilder(URI.create(base+"/api/v2/identity/members/"+id)).timeout(Duration.ofSeconds(4))
                .header("Cookie","solace_scope="+token).header("X-Scope-Expected-Tenant",tenant).GET().build();
            var response=http.send(req,HttpResponse.BodyHandlers.ofString());
            if(response.statusCode()!=200) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
            return json.readValue(response.body(),com.solaceai.api.identity.IdentityContracts.Member.class);
        } catch(ResponseStatusException e) { throw e; }
        catch(Exception e) { if(e instanceof InterruptedException) Thread.currentThread().interrupt(); throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE); }
    }
    public static void student(Session s) {
        if(s.roles().stream().noneMatch(r->"STUDENT".equals(r.role()))) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
    }
}
