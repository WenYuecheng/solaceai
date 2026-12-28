package com.solaceai.framework.governance;

import org.apache.skywalking.apm.toolkit.trace.SpanRef;
import org.apache.skywalking.apm.toolkit.trace.TraceContext;
import org.apache.skywalking.apm.toolkit.trace.Tracer;

/** Manual async span with a fixed operation name and allowlisted tags. */
public final class GovernanceTrace {
    private final SpanRef span;
    private final String traceId;

    private GovernanceTrace(SpanRef span, String traceId) {
        this.span = span;
        this.traceId = traceId;
    }

    public static GovernanceTrace gatewayRequest(String generatedRequestId) {
        SpanRef span = Tracer.createLocalSpan("gateway.request");
        String traceId;
        try {
            traceId = TraceContext.traceId();
            span.tag("request.id", generatedRequestId);
            span.prepareForAsync();
        } finally {
            Tracer.stopSpan();
        }
        return new GovernanceTrace(span, traceId == null || traceId.isEmpty() ? "unavailable" : traceId);
    }

    public String traceId() { return traceId; }

    public void finish(String signal) {
        try {
            span.tag("reactor.signal", signal);
        } finally {
            span.asyncFinish();
        }
    }
}
