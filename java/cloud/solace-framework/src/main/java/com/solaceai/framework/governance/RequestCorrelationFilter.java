package com.solaceai.framework.governance;

import org.springframework.core.Ordered;
import org.springframework.web.server.ServerWebExchange;
import org.springframework.web.server.WebFilter;
import org.springframework.web.server.WebFilterChain;
import reactor.core.publisher.Mono;

import java.util.UUID;

/** Carries only an opaque request identifier. Never reads bodies or credentials. */
public final class RequestCorrelationFilter implements WebFilter, Ordered {
    public static final String HEADER = "X-Request-Id";
    private static final org.slf4j.Logger LOG = org.slf4j.LoggerFactory.getLogger(RequestCorrelationFilter.class);

    @Override public int getOrder() { return Ordered.HIGHEST_PRECEDENCE + 10; }

    @Override public Mono<Void> filter(ServerWebExchange exchange, WebFilterChain chain) {
        return Mono.defer(() -> {
            String id = UUID.randomUUID().toString();
            long started = System.nanoTime();
            exchange.getResponse().getHeaders().set(HEADER, id);
            var request = exchange.getRequest().mutate().headers(h -> h.set(HEADER, id)).build();
            var trace = GovernanceTrace.gatewayRequest(id);
            return Mono.defer(() -> chain.filter(exchange.mutate().request(request).build()))
                    .contextWrite(c -> c.put(HEADER, id).put("skywalking.traceId", trace.traceId()))
                    .doFinally(signal -> {
                        trace.finish(signal.name());
                        LOG.info("requestId={} traceId={} signal={} elapsedMs={}",
                                id, trace.traceId(), signal, (System.nanoTime() - started) / 1_000_000);
                    });
        });
    }
}
