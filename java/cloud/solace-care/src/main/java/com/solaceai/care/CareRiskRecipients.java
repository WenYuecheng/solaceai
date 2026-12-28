package com.solaceai.care;

import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Profile;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.cloud.client.loadbalancer.LoadBalancerClient;
import tools.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.*;

@RestController
@Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("${solace.p3-enabled:false} and ${solace.p4-enabled:false}")
public class CareRiskRecipients {
    private final JdbcTemplate db;
    private final String secret,url;
    private final ObjectMapper json;
    private final LoadBalancerClient discovery;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    public CareRiskRecipients(JdbcTemplate db,@Value("${solace.internal-secret}") String secret,
            @Value("${solace.identity-url}") String url,ObjectMapper json,LoadBalancerClient discovery) {
        this.db=db;this.secret=secret;this.url=url;this.json=json;this.discovery=discovery;
    }
    private static String enc(String s) { return URLEncoder.encode(s,StandardCharsets.UTF_8); }
    @GetMapping("/internal/care/risks/{eventId}")
    public Map<String,Object> recipients(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,
            @PathVariable String eventId,@RequestParam String tenant) {
        if(!InternalAccess.authorized(secret,supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        var rows=db.queryForList("select s.campus,s.department from care_risk r join care_turn t on t.tenant=r.tenant and t.member_id=r.member_id and t.run_id=r.run_id join care_session s on s.tenant=t.tenant and s.member_id=t.member_id and s.session_id=t.session_id where r.tenant=? and r.event_id=?",tenant,eventId);
        if(rows.isEmpty()) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        String campus=(String)rows.getFirst().get("campus"),department=(String)rows.getFirst().get("department");
        if(campus==null || campus.isBlank()) return Map.of("tenant",tenant,"eventId",eventId,"recipients",List.of());
        try {
            String base=url;
            if(base.isBlank()) {
                var instance=discovery.choose("solace-identity");
                if(instance==null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
                base=instance.getUri().toString();
            }
            String path="/internal/duty/recipients?tenant="+enc(tenant)+"&campus="+enc(campus)
                +(department==null?"":"&department="+enc(department));
            var request=HttpRequest.newBuilder(URI.create(base+path)).timeout(Duration.ofSeconds(4))
                .header(InternalAccess.SECRET_HEADER,secret).GET().build();
            var response=http.send(request,HttpResponse.BodyHandlers.ofString());
            if(response.statusCode()!=200) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
            String[] recipients=json.readValue(response.body(),String[].class);
            if(recipients==null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
            return Map.of("tenant",tenant,"eventId",eventId,"recipients",Arrays.stream(recipients).distinct().toList());
        } catch(ResponseStatusException e) { throw e; }
        catch(Exception e) {
            if(e instanceof InterruptedException) Thread.currentThread().interrupt();
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Identity unavailable");
        }
    }
}
