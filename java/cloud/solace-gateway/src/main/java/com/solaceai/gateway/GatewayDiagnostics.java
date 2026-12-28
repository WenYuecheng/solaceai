package com.solaceai.gateway;

import com.solaceai.api.legacy.LegacyHealthClient;
import com.solaceai.framework.governance.SentinelResources;
import com.alibaba.csp.sentinel.slots.block.BlockException;
import jakarta.annotation.PreDestroy;
import java.time.Duration;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

@RestController
public class GatewayDiagnostics {
    private final LegacyHealthClient client;
    private final String revision;
    private final GatewayRoutePolicy policy;
    private final reactor.core.scheduler.Scheduler workers =
            Schedulers.newBoundedElastic(8, 32, "legacy-health");

    public GatewayDiagnostics(LegacyHealthClient client, GatewayRoutePolicy policy,
            @Value("${solace.gateway.config-revision:local}") String revision) {
        this.client = client;
        this.policy = policy;
        this.revision = revision;
    }

    @GetMapping("/gateway/info")
    public Map<String, String> info() {
        return Map.of("configRevision", revision);
    }

    @GetMapping("/gateway/legacy-health")
    public Mono<Map<String, String>> legacyHealth() {
        if (!policy.legacyMode()) {
            return Mono.error(new ResponseStatusException(HttpStatus.NOT_FOUND));
        }
        return SentinelResources.guardMono(SentinelResources.READ, () ->
                Mono.fromCallable(() -> client.health().get("status"))
                        .subscribeOn(workers)
                        .timeout(Duration.ofSeconds(3))
                        .map(status -> Map.of("status", "UP".equals(status) ? "UP" : "DOWN")))
                .onErrorMap(BlockException.class, error ->
                        new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS, "Read capacity exceeded"))
                .onErrorMap(error -> !(error instanceof ResponseStatusException), error ->
                        new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Legacy unavailable"));
    }

    @PreDestroy
    void close() {
        workers.dispose();
    }
}
