package com.solaceai.identity;

import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.cloud.client.loadbalancer.LoadBalanced;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import java.net.http.HttpClient;
import java.time.Duration;

@Component
public class TenantReadiness {
    private final RestClient client;
    private final String secret;
    public TenantReadiness(@LoadBalanced RestClient.Builder builder, @Value("${solace.internal-secret}") String secret) {
        this.client = builder.baseUrl("http://solace-tenant").build();
        this.secret = secret;
    }
    public boolean ready(String tenant) {
        if (secret.isBlank() || tenant == null) return false;
        try {
            return Boolean.TRUE.equals(client.get().uri("/internal/tenants/{id}/ready",tenant)
                .header(InternalAccess.SECRET_HEADER,secret).retrieve().body(Boolean.class));
        } catch (RuntimeException unavailable) { return false; }
    }
    public Object onboard(com.solaceai.api.identity.IdentityContracts.Onboard body) {
        if(secret.isBlank()) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
        try {
            return client.post().uri("/internal/onboard").header(InternalAccess.SECRET_HEADER,secret)
                .body(body).retrieve().body(Object.class);
        } catch (RestClientResponseException e) {
            if(e.getStatusCode().value()==409) throw new ResponseStatusException(HttpStatus.CONFLICT);
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
        } catch (RuntimeException e) { throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE); }
    }
    @Configuration
    static class ClientConfig {
        @Bean @LoadBalanced RestClient.Builder identityRestClientBuilder() { var http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
            var factory=new JdkClientHttpRequestFactory(http);
            factory.setReadTimeout(Duration.ofSeconds(4));
            return RestClient.builder().requestFactory(factory); }
    }
}
