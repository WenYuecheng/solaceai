package com.solaceai.notify;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;
import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import com.solaceai.notify.Contracts.*;

@Component
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("'${solace.notify.owner}' == 'notify'")
@org.springframework.context.annotation.Profile({"p3","test"})
@ConditionalOnProperty(name={"solace.p3-enabled","solace.p4-enabled"},havingValue="true")
public class Dispatch {
    private final NotifyStore store;
    private final CareClient care;
    private final String mode;
    private final URI sink;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).followRedirects(HttpClient.Redirect.NEVER)
        .proxy(new java.net.ProxySelector() {
            public java.util.List<java.net.Proxy> select(URI uri) { return java.util.List.of(java.net.Proxy.NO_PROXY); }
            public void connectFailed(URI uri,java.net.SocketAddress address,java.io.IOException error) {}
        }).build();
    public Dispatch(NotifyStore store,CareClient care,@Value("${solace.notify.mode}") String mode,
            @Value("${solace.notify.sink-url}") String sink) {
        this.store=store;this.care=care;this.mode=mode;
        this.sink=DeliveryDiagnostics.controlledSink(sink);
        if(!mode.equals("log")&&!mode.equals("loopback")) throw new IllegalArgumentException("Unsupported notification mode");
        if(mode.equals("loopback") && this.sink==null) throw new IllegalArgumentException("Loopback sink required");
    }
    public void deliver(String id,String tenant,String eventId,String recipient) {
        String owner=store.claim(id);
        if(owner==null) return;
        try {
            Risk risk=care.risk(new Event(tenant,eventId,"CARE_RISK_REGISTERED",1));
            var event=new Event(tenant,eventId,"CARE_RISK_REGISTERED",1);
            if(risk.recipients().isEmpty()) store.dead(event,"NO_DUTY");
            store.reconcileDuty(event,risk);
            if(!risk.recipients().contains(recipient)) { store.finish(id,owner,"SUPPRESSED"); return; }
        } catch(Exception unavailable) { store.validationFailed(id,owner); return; }
        if(mode.equals("log")) { store.finish(id,owner,"LOG_ONLY"); return; }
        // Once a send starts, any failure is ambiguous and requires manual verification.
        try {
            var req=HttpRequest.newBuilder(sink).timeout(Duration.ofSeconds(5)).header("Content-Type","application/json")
                .POST(HttpRequest.BodyPublishers.ofString("{\"eventId\":\""+eventId+"\",\"recipient\":\""+recipient+"\",\"message\":\"请登录核查\"}")).build();
            var response=http.send(req,HttpResponse.BodyHandlers.discarding());
            store.finish(id,owner,response.statusCode()==200?"DELIVERED":"UNKNOWN");
        } catch(Exception uncertain) {
            if(uncertain instanceof InterruptedException) Thread.currentThread().interrupt();
            store.finish(id,owner,"UNKNOWN");
        }
    }
    @Scheduled(fixedDelayString="${solace.notify.dispatch-ms:2000}")
    public void tick() {
        store.expire();
        for(var r:store.pending()) deliver((String)r.get("id"),(String)r.get("tenant"),(String)r.get("event_id"),(String)r.get("recipient"));
    }
}
