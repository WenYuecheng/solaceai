package com.solaceai.framework.governance;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import reactor.core.publisher.Mono;

import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfEnvironmentVariable(named = "SOLACE_TEST_SKYWALKING", matches = "true")
class SkyWalkingAgentTest {
    @Test void toolkitAgentCreatesTraceAndFilterCarriesOnlyOpaqueId() {
        String id = java.util.UUID.randomUUID().toString();
        GovernanceTrace trace = GovernanceTrace.gatewayRequest(id);
        assertNotEquals("unavailable", trace.traceId());
        trace.finish("onComplete");
        var exchange = MockServerWebExchange.from(MockServerHttpRequest.get("/?secret=private")
                .header("Authorization", "Bearer private")
                .header(RequestCorrelationFilter.HEADER, "private").build());
        var traceId = new AtomicReference<String>();
        new RequestCorrelationFilter().filter(exchange, e -> Mono.deferContextual(ctx -> {
            traceId.set(ctx.get("skywalking.traceId"));
            return Mono.empty();
        })).block();
        assertNotEquals("unavailable", traceId.get());
        assertNotEquals("private", exchange.getResponse().getHeaders().getFirst(RequestCorrelationFilter.HEADER));
    }
}
