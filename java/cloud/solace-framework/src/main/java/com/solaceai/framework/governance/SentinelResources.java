package com.solaceai.framework.governance;

import com.alibaba.csp.sentinel.SphU;
import com.alibaba.csp.sentinel.slots.block.BlockException;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.function.Supplier;

public final class SentinelResources {
    public static final String READ = "solace.read";
    public static final String MODEL = "solace.model";
    public static final String ALERT = "solace.alert";

    private SentinelResources() {}

    public static <T> Mono<T> guardMono(String resource, Supplier<Mono<T>> action) {
        return Mono.defer(() -> {
            try {
                var entry = SphU.asyncEntry(resource);
                return Mono.defer(action).doFinally(signal -> entry.exit());
            } catch (BlockException blocked) {
                return Mono.error(blocked);
            }
        });
    }

    public static <T> Flux<T> guardFlux(String resource, Supplier<Flux<T>> action) {
        return Flux.defer(() -> {
            try {
                var entry = SphU.asyncEntry(resource);
                return Flux.defer(action).doFinally(signal -> entry.exit());
            } catch (BlockException blocked) {
                return Flux.error(blocked);
            }
        });
    }
}
