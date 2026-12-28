package com.solaceai.framework.governance;

import com.alibaba.csp.sentinel.slots.block.BlockException;
import com.alibaba.csp.sentinel.slots.block.flow.FlowRuleManager;
import org.junit.jupiter.api.Test;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import reactor.core.publisher.Mono;

import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class GovernanceTest {
    @Test void snapshotsAreAtomicAndRollbackRestoresDefaults() {
        RuleSnapshot snapshot = new RuleSnapshot();
        String previous = snapshot.current();
        assertTrue(snapshot.install("read.qps=1\nmodel.qps=2\nalert.qps=3"));
        assertEquals(3, FlowRuleManager.getRules().size());
        String valid = snapshot.current();
        assertFalse(snapshot.install("read.qps=100\nmodel.qps=NaN\nalert.qps=3"));
        assertFalse(snapshot.install(null));
        assertFalse(snapshot.install("read.qps=9"));
        assertEquals(valid, snapshot.current());
        assertEquals(1, FlowRuleManager.getRules().stream()
                .filter(r -> r.getResource().equals(SentinelResources.READ)).findFirst().orElseThrow().getCount());
        assertTrue(snapshot.install(previous));
        snapshot.restoreDefaults();
        assertEquals(previous, snapshot.current());
    }

    @Test void limitsOneResourceWithoutBlockingTheOthers() {
        RuleSnapshot rules = new RuleSnapshot();
        try {
            assertTrue(rules.install("read.qps=1\nmodel.qps=100\nalert.qps=100"));
            int blocked = 0;
            for (int i = 0; i < 20; i++) {
                try { SentinelResources.guardMono(SentinelResources.READ, () -> Mono.just(1)).block(); }
                catch (RuntimeException error) {
                    if (error.getCause() instanceof BlockException) blocked++;
                    else throw error;
                }
            }
            assertTrue(blocked > 0);
            assertEquals(2, SentinelResources.guardMono(SentinelResources.MODEL, () -> Mono.just(2)).block());
            assertEquals(3, SentinelResources.guardMono(SentinelResources.ALERT, () -> Mono.just(3)).block());
        } finally { rules.restoreDefaults(); }
    }

    @Test void correlationRejectsArbitraryHeaderContent() {
        var exchange = MockServerWebExchange.from(MockServerHttpRequest.get("/")
                .header(RequestCorrelationFilter.HEADER, "private-token").build());
        var forwarded = new AtomicReference<String>();
        new RequestCorrelationFilter().filter(exchange, e -> {
            forwarded.set(e.getRequest().getHeaders().getFirst(RequestCorrelationFilter.HEADER));
            return Mono.empty();
        }).block();
        assertNotEquals("private-token", forwarded.get());
        assertEquals(forwarded.get(), exchange.getResponse().getHeaders().getFirst(RequestCorrelationFilter.HEADER));
        assertDoesNotThrow(() -> java.util.UUID.fromString(forwarded.get()));
    }
}
