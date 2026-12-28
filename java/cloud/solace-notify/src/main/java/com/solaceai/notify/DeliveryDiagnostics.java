package com.solaceai.notify;

import java.net.*;
import java.net.http.*;
import java.time.Duration;
import java.util.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.ObjectMapper;

/** Configuration inspection and synthetic, loopback-only delivery checks. */
@Component
public class DeliveryDiagnostics {
    private final NotifyStore store;
    private final ObjectMapper json;
    private final String mode,owner;
    private final URI sink;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2))
        .followRedirects(HttpClient.Redirect.NEVER).proxy(new ProxySelector() {
            public List<Proxy> select(URI uri) { return List.of(Proxy.NO_PROXY); }
            public void connectFailed(URI uri,SocketAddress address,java.io.IOException error) {}
        }).build();
    public DeliveryDiagnostics(NotifyStore store,ObjectMapper json,@Value("${solace.notify.mode}") String mode,
        @Value("${solace.notify.owner}") String owner,@Value("${solace.notify.sink-url}") String address) {
        this.store=store;this.json=json;this.mode=mode;this.owner=owner;
        this.sink=controlledSink(address);
    }
    static URI controlledSink(String address) {
        try {
            URI uri=URI.create(address);
            if(!"http".equals(uri.getScheme()) || !Set.of("127.0.0.1","[::1]").contains(uri.getHost())
                || uri.getPort()<1 || uri.getPort()>65535 || uri.getUserInfo()!=null
                || uri.getRawQuery()!=null || uri.getRawFragment()!=null || uri.getRawPath()==null
                || uri.getRawPath().isBlank()) return null;
            return uri;
        } catch(RuntimeException e) { return null; }
    }
    private boolean available() { return "notify".equals(owner) && "loopback".equals(mode) && sink!=null; }
    public Map<String,Object> status() {
        return Map.of("mode",Set.of("log","loopback").contains(mode)?mode:"unknown",
            "owner",Set.of("notify","migration","disabled").contains(owner)?owner:"unknown",
            "loopbackConfigured",sink!=null,"testAvailable",available(),"smtpSupported",false,
            "message","Synthetic loopback checks do not verify real mail delivery");
    }
    public Map<String,Object> test(String tenant,String actor) {
        if(!available()) throw new ResponseStatusException(HttpStatus.CONFLICT,"Controlled loopback delivery is unavailable");
        String probe=store.startProbe(tenant,actor);
        try {
            var payload=Map.of("eventId","probe-"+probe,"recipient","synthetic-"+probe,
                "message","Synthetic notification test","synthetic",true);
            var request=HttpRequest.newBuilder(sink).timeout(Duration.ofSeconds(5))
                .header("Content-Type","application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(payload))).build();
            int code=http.send(request,HttpResponse.BodyHandlers.discarding()).statusCode();
            if(code!=200) throw new IllegalStateException("Unconfirmed");
        } catch(Exception e) {
            if(e instanceof InterruptedException) Thread.currentThread().interrupt();
            store.finishProbe(tenant,probe,"UNKNOWN");
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Synthetic probe outcome unconfirmed");
        }
        store.finishProbe(tenant,probe,"LOOPBACK_ACCEPTED");
        return Map.of("probeId",probe,"status","LOOPBACK_ACCEPTED");
    }
}
