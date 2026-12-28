package com.solaceai.care;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;
import org.springframework.web.server.ResponseStatusException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.annotation.PreDestroy;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

@RestController
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareChat {
    public record Request(String sessionId,String message,String runId,String modelBackend,Boolean cloudAuthorized) {}
    private final CareIdentity identity;
    private final CareStore store;
    private final AgentPort agent;
    private final Set<String> cloudTenants;
    private final ExecutorService workers=Executors.newVirtualThreadPerTaskExecutor();
    private final ScheduledExecutorService heartbeat=Executors.newSingleThreadScheduledExecutor();
    public CareChat(CareIdentity identity,CareStore store,AgentPort agent,@Value("${solace.care.cloud-tenants:}") String cloudTenants) {
        this.identity=identity;this.store=store;this.agent=agent;
        this.cloudTenants=new HashSet<>(Arrays.asList(cloudTenants.split(",")));
    }
    @PostMapping(value="/api/chat/stream",produces=MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter stream(HttpServletRequest http,@RequestBody Request request,jakarta.servlet.http.HttpServletResponse response) {
        var session=identity.verify(http); CareIdentity.student(session);
        if(request==null || request.message()==null || request.message().isBlank() || request.message().length()>8192)
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY,"Invalid message");
        String run=request.runId()==null ? CareStore.id() : request.runId();
        if(!run.matches("[a-fA-F0-9]{32}")) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY,"Invalid run ID");
        String model=request.modelBackend()==null ? "local" : request.modelBackend();
        if(!Set.of("local","cloud").contains(model)) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY,"Invalid model");
        boolean cloud=Boolean.TRUE.equals(request.cloudAuthorized()) && cloudTenants.contains(session.tenantId());
        if(model.equals("cloud") && !cloud) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Cloud use not authorized");
        var claim=store.begin(session,request.sessionId(),run,request.message(),model,cloud);
        response.setHeader("Cache-Control","no-cache");response.setHeader("X-Accel-Buffering","no");
        SseEmitter emitter=new SseEmitter(0L);
        AtomicBoolean connected=new AtomicBoolean(true);
        emitter.onCompletion(()->connected.set(false)); emitter.onError(e->connected.set(false)); emitter.onTimeout(()->connected.set(false));
        workers.submit(()->{
            ScheduledFuture<?> renewal=null;
            try {
                emit(emitter,connected,claim,"meta",Map.of());
                emit(emitter,connected,claim,"status",Map.of("message","正在处理对话"));
                if(claim.replay()!=null) { publish(emitter,connected,claim,claim.replay()); return; }
                renewal=heartbeat.scheduleAtFixedRate(()->{
                    try { store.renew(claim); } catch(RuntimeException ignored) { /* completion checks lease */ }
                },30,30,TimeUnit.SECONDS);
                var trace=new RunTrace();
                var result=agent.run(claim.input(),new AgentPort.Observer() {
                    public boolean cancelled() { return !connected.get(); }
                    public void risk(String source) { store.risk(claim,source); }
                    public Optional<String> restore(String node,String key) {
                        return store.restore(claim,node,key);
                    }
                    public void checkpoint(String node,String key,String value) {
                        store.checkpoint(claim,node,key,value);
                    }
                    public void event(String type,Object data) {
                        if("step".equals(type)) trace.capture(data);
                        if(Set.of("status","step","token","replace","citation").contains(type))
                            emit(emitter,connected,claim,type,data);
                    }
                });
                if(!connected.get()) { store.abandon(claim); return; }
                store.complete(claim,result,trace);
                publish(emitter,connected,claim,result);
            } catch(Exception e) {
                if(claim.replay()==null) try { store.abandon(claim); } catch(RuntimeException ignored) { }
                emit(emitter,connected,claim,"error",Map.of("message","回复暂时无法完成，请重试。"));
            } finally {
                if(renewal!=null) renewal.cancel(false);
                if(connected.get()) emitter.complete();
            }
        });
        return emitter;
    }
    private void publish(SseEmitter e,AtomicBoolean connected,CareStore.Claim c,AgentPort.Result result) {
        // Browser chunks are emitted only after review and commit. The model response is buffered.
        String answer=result.answer();
        for(int offset=0;offset<answer.length();) {
            int end=answer.offsetByCodePoints(offset,Math.min(32,answer.codePointCount(offset,answer.length())));
            emit(e,connected,c,"token",Map.of("content",answer.substring(offset,end),"source","reviewed_buffer"));
            offset=end;
        }
        emit(e,connected,c,"replace",Map.of("content",answer));
        emit(e,connected,c,"citation",Map.of("citations",result.evidence()==null?List.of():result.evidence().stream()
            .map(x->Map.of("chunkId",x.id(),"title",x.title(),"source",x.title(),"preview",x.text(),"content",x.text())).toList()));
        emit(e,connected,c,"done",Map.of("messageId",c.run(),"traceStatus","completed"));
    }
    private void emit(SseEmitter e,AtomicBoolean connected,CareStore.Claim c,String type,Object data) {
        if(!connected.get()) return;
        var payload=new LinkedHashMap<String,Object>();
        if(type.equals("step") && data instanceof Map<?,?> step) {
            String node=Objects.toString(step.get("node"),"agent");
            String status=Objects.toString(step.get("status"),"completed");
            String normalized=switch(status) {
                case "started" -> "running";
                case "failed" -> "failed";
                case "degraded","over_budget","summary_unavailable","local_rule_rejected","structured_review_unavailable","structured_review_rejected","classifier_unavailable","invalid_classifier_label" -> "degraded";
                default -> "completed";
            };
            var detail=new LinkedHashMap<String,Object>();
            detail.put("id",node);detail.put("sequence",switch(node) {
                case "risk" -> 1; case "selection" -> 2; case "search_memory" -> 3;
                case "search_knowledge" -> 4; case "context" -> 5; case "response" -> 6; case "review" -> 7; default -> 8;
            });
            detail.put("stage",switch(node) { case "search_memory" -> "memory_search"; case "search_knowledge" -> "retrieval"; default -> node; });
            detail.put("title",node);detail.put("why","处理当前对话");detail.put("result",status);
            detail.put("status",normalized);detail.put("startedAt",java.time.Instant.now().toString());detail.put("durationMs",null);
            if(step.get("firstModelOutputMillis") instanceof Number n && n.longValue()>=0)
                detail.put("firstModelOutputMillis",n);
            if(step.get("retrievalDetails") instanceof Map<?,?> details) {
                if(details.get("retrievalDetails") instanceof List<?> groups) detail.put("retrievalDetails",groups);
                if(details.get("degradedReasons") instanceof List<?> reasons) detail.put("degradedReasons",reasons);
            }
            payload.put("step",detail);
        } else if(data instanceof Map<?,?> map) map.forEach((k,v)->{ if(k instanceof String key) payload.put(key,v); });
        else if(type.equals("step")) payload.put("step",data);
        else if(data instanceof String s) payload.put(type.equals("status")?"message":"content",s);
        payload.put("type",type); payload.put("sessionId",c.session());payload.put("runId",c.run());
        try { e.send(SseEmitter.event().name(type).data(payload)); }
        catch(Exception ex) { connected.set(false); }
    }
    @PreDestroy public void stop() { workers.shutdown();heartbeat.shutdown(); }
}
