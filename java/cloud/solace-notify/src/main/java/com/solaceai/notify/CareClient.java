package com.solaceai.notify;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import com.solaceai.notify.Contracts.*;

@Component
public class CareClient {
    private final String base,secret;
    private final ObjectMapper json;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    public CareClient(@Value("${solace.care-url}") String base,@Value("${solace.internal-secret}") String secret,ObjectMapper json) {
        this.base=base;this.secret=secret;this.json=json;
    }
    private <T> T call(String path,Object body,Class<T> type) {
        if(secret.isBlank()) throw new IllegalStateException("Internal access unavailable");
        try {
            var b=HttpRequest.newBuilder(URI.create(base+path)).timeout(Duration.ofSeconds(5))
                .header(InternalAccess.SECRET_HEADER,secret);
            if(body==null) b.GET();
            else b.header("Content-Type","application/json").POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(body)));
            var r=http.send(b.build(),HttpResponse.BodyHandlers.ofString());
            if(r.statusCode()!=200) throw new IllegalStateException("Care request failed");
            return json.readValue(r.body(),type);
        } catch(InterruptedException e) { Thread.currentThread().interrupt();throw new IllegalStateException("Interrupted"); }
        catch(Exception e) { throw new IllegalStateException("Care unavailable"); }
    }
    public Claim claim() { return call("/internal/care/outbox/claim",java.util.Map.of(),Claim.class); }
    public void confirm(Receipt receipt) { call("/internal/care/outbox/confirm",receipt,java.util.Map.class); }
    public Risk risk(Event e) {
        if(!e.valid()) throw new IllegalArgumentException("Invalid event");
        Risk r=call("/internal/care/risks/"+e.eventId()+"?tenant="+e.tenant(),null,Risk.class);
        if(!e.tenant().equals(r.tenant())||!e.eventId().equals(r.eventId())||r.recipients()==null
            ||r.recipients().stream().anyMatch(x->!Contracts.id(x))) throw new IllegalStateException("Risk scope rejected");
        return r;
    }
}
