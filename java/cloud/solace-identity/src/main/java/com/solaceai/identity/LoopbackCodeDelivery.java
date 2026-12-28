package com.solaceai.identity;

import tools.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;
import java.net.*;
import java.net.http.*;
import java.time.Duration;
import java.util.List;
import java.util.Map;

/** Optional local delivery gateway. Credentials and codes are never logged. */
@Component
@ConditionalOnProperty(name="solace.identity.delivery.url")
public class LoopbackCodeDelivery implements CodeDelivery {
    private final URI uri;
    private final String secret;
    private final ObjectMapper json;
    private final HttpClient client;
    public LoopbackCodeDelivery(@Value("${solace.identity.delivery.url}") String url,
        @Value("${solace.identity.delivery.secret:}") String secret,ObjectMapper json) {
        this.uri=URI.create(url);
        if(!"http".equals(uri.getScheme()) || !"127.0.0.1".equals(uri.getHost()) || uri.getPort()<1
            || uri.getUserInfo()!=null || uri.getQuery()!=null || uri.getFragment()!=null
            || uri.getPath()==null || uri.getPath().isBlank() || secret.length()<32 || secret.contains("\n") || secret.contains("\r"))
            throw new IllegalArgumentException("Invalid local delivery configuration");
        this.secret=secret;this.json=json;
        this.client=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(3))
            .followRedirects(HttpClient.Redirect.NEVER).proxy(new ProxySelector() {
                public List<Proxy> select(URI ignored) { return List.of(Proxy.NO_PROXY); }
                public void connectFailed(URI ignored,SocketAddress address,java.io.IOException error) {}
            }).build();
    }
    public boolean available() { return true; }
    public void deliver(String email,String code) {
        try {
            var request=HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(5))
                .header("Authorization","Bearer "+secret).header("Content-Type","application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(Map.of("email",email,"code",code,"expiresIn",300)))).build();
            var response=client.send(request,HttpResponse.BodyHandlers.discarding());
            if(response.statusCode()<200 || response.statusCode()>=300) throw new IllegalStateException("Delivery failed");
        } catch(InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Delivery interrupted");
        } catch(Exception e) { throw new IllegalStateException("Delivery failed"); }
    }
}
