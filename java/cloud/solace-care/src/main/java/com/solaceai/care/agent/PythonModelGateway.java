package com.solaceai.care.agent;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import com.solaceai.care.AgentPort.Message;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import java.util.*;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.io.ByteArrayOutputStream;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.Flow;

@Component
public class PythonModelGateway implements ModelGateway {
    private final URI local;
    private final URI cloud;
    private final String localToken, cloudToken, cloudModel;
    private final ObjectMapper json;
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2))
            .followRedirects(HttpClient.Redirect.NEVER).build();

    public PythonModelGateway(ObjectMapper json,
            @Value("${solace.agent.local-url:http://127.0.0.1:18181}") String localUrl,
            @Value("${solace.agent.local-token:}") String localToken,
            @Value("${solace.agent.cloud-url:}") String cloudUrl,
            @Value("${solace.agent.cloud-token:}") String cloudToken,
            @Value("${solace.agent.cloud-model:}") String cloudModel) {
        this.json=json; this.local=localEndpoint(localUrl); this.localToken=localToken;
        this.cloud=cloudUrl.isBlank() ? null : cloudEndpoint(cloudUrl);
        this.cloudToken=cloudToken; this.cloudModel=cloudModel;
    }
    static URI localEndpoint(String value) {
        URI u=URI.create(value);
        if (!"http".equals(u.getScheme()) || !"127.0.0.1".equals(u.getHost()) || u.getPort()<1
                || u.getUserInfo()!=null || u.getQuery()!=null || u.getFragment()!=null
                || !(u.getPath().isEmpty() || "/".equals(u.getPath())))
            throw new IllegalArgumentException("Numeric loopback gateway required");
        return URI.create("http://127.0.0.1:"+u.getPort());
    }
    private static URI cloudEndpoint(String value) {
        URI u=URI.create(value);
        if (!"https".equals(u.getScheme()) || u.getHost()==null || u.getUserInfo()!=null
                || u.getQuery()!=null || u.getFragment()!=null || !(u.getPath().isEmpty() || "/".equals(u.getPath())))
            throw new IllegalArgumentException("HTTPS cloud origin required");
        return URI.create("https://"+u.getRawAuthority());
    }
    public boolean cloudConfigured() {
        return cloud!=null && !cloudToken.isBlank() && !cloudModel.isBlank();
    }
    @Override public Completion complete(String path, boolean authorized, String alias, List<Message> messages) {
        if (!Set.of("solace-emotion","solace-response").contains(alias)) throw new IllegalArgumentException("Unknown adapter");
        boolean useCloud="cloud".equals(path);
        if (!useCloud && !"local".equals(path)) throw new IllegalArgumentException("Unknown model path");
        if (useCloud && (!authorized || !cloudConfigured()))
            throw new SecurityException("Cloud model unavailable or unauthorized");
        if (messages.isEmpty() || messages.size()>64 || messages.stream().anyMatch(m ->
                !Set.of("system","user","assistant").contains(m.role()) || m.content()==null || m.content().isBlank()))
            throw new IllegalArgumentException("Invalid messages");
        boolean emotion=alias.equals("solace-emotion");
        // Cloud receives only the caller's already projected messages.
        Map<String,Object> payload=new LinkedHashMap<>();
        payload.put("model",useCloud ? cloudModel : alias);
        payload.put("messages",messages); payload.put("max_tokens",emotion ? 16 : 256);
        payload.put("temperature",0); payload.put("stream",!emotion && !useCloud);
        try {
            HttpRequest.Builder request=HttpRequest.newBuilder(URI.create((useCloud ? cloud : local)+"/v1/chat/completions"))
                    .timeout(Duration.ofSeconds(30)).header("Content-Type","application/json")
                    .header("X-Solace-Timeout","30").POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(payload)));
            String token=useCloud ? cloudToken : localToken;
            if (!token.isBlank()) request.header("Authorization","Bearer "+token);
            long started=System.nanoTime();
            AtomicLong first=new AtomicLong(-1);
            var future=http.sendAsync(request.build(), info->
                    new TimedSubscriber(started,first,info.headers().firstValue("Content-Type").orElse("").startsWith("text/event-stream")));
            HttpResponse<String> response;
            try { response=future.get(30,TimeUnit.SECONDS); }
            catch (TimeoutException e) { future.cancel(true); throw new IllegalStateException("Model deadline exceeded"); }
            catch (ExecutionException e) { throw new IllegalStateException("Model transport failed"); }
            catch (InterruptedException e) { future.cancel(true); throw e; }
            if (response.statusCode()!=200 || response.body().length()>262144)
                throw new IllegalStateException("Model gateway unavailable");
            String expected=useCloud ? cloudModel : alias;
            String type=response.headers().firstValue("Content-Type").orElse("");
            if (type.startsWith("text/event-stream")) {
                StringBuilder result=new StringBuilder(); boolean done=false,identified=false; long in=-1,out=-1;
                for (String line:response.body().split("\\R")) {
                    if (!line.startsWith("data:")) continue;
                    String data=line.substring(5).trim();
                    if (data.equals("[DONE]")) { done=true; break; }
                    JsonNode chunk=json.readTree(data);
                    if (chunk.path("usage").has("prompt_tokens")) in=chunk.path("usage").path("prompt_tokens").asLong(-1);
                    if (chunk.path("usage").has("completion_tokens")) out=chunk.path("usage").path("completion_tokens").asLong(-1);
                    if (chunk.has("error") || (chunk.hasNonNull("model") && !expected.equals(chunk.path("model").asText())))
                        throw new IllegalStateException("Invalid model stream");
                    if (chunk.hasNonNull("model")) identified=true;
                    for (JsonNode choice:chunk.path("choices")) {
                        JsonNode delta=choice.path("delta");
                        if (delta.has("tool_calls") || delta.has("function_call")) throw new IllegalStateException("Unexpected model tool");
                        result.append(delta.path("content").asText(""));
                    }
                }
                if (!done || !identified) throw new IllegalStateException("Incomplete or unidentified model stream");
                return new Completion(checked(result.toString()),in,out,first.get());
            }
            JsonNode data=json.readTree(response.body());
            if (!expected.equals(data.path("model").asText())) throw new IllegalStateException("Adapter identity mismatch");
            JsonNode message=data.path("choices").path(0).path("message");
            if (message.has("tool_calls") || message.has("function_call")) throw new IllegalStateException("Unexpected model tool");
            return new Completion(checked(message.path("content").asText()),
                    data.path("usage").path("prompt_tokens").asLong(-1),data.path("usage").path("completion_tokens").asLong(-1));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt(); throw new IllegalStateException("Model interrupted",e);
        }
    }
    /** Measures receipt of the first nonempty SSE content delta. Browser events remain withheld. */
    private class TimedSubscriber implements HttpResponse.BodySubscriber<String> {
        private final HttpResponse.BodySubscriber<String> delegate=HttpResponse.BodySubscribers.ofString(StandardCharsets.UTF_8);
        private final long started;
        private final AtomicLong first;
        private final boolean streaming;
        private final ByteArrayOutputStream line=new ByteArrayOutputStream();
        private Flow.Subscription subscription;
        private int size;
        TimedSubscriber(long started,AtomicLong first,boolean streaming) { this.started=started; this.first=first; this.streaming=streaming; }
        public CompletionStage<String> getBody() { return delegate.getBody(); }
        public void onSubscribe(Flow.Subscription s) { subscription=s; delegate.onSubscribe(s); }
        public void onNext(List<ByteBuffer> buffers) {
            for (ByteBuffer original:buffers) {
                size+=original.remaining();
                if (size>262144) { subscription.cancel(); delegate.onError(new IllegalStateException("Model response too large")); return; }
                if (!streaming || first.get()>=0) continue;
                ByteBuffer b=original.duplicate();
                while (b.hasRemaining() && first.get()<0) {
                    int c=b.get() & 255;
                    if (c=='\n') {
                        String row=line.toString(StandardCharsets.UTF_8); line.reset();
                        if (row.startsWith("data:")) {
                            try {
                                var chunk=json.readTree(row.substring(5).trim());
                                for (var choice:chunk.path("choices")) {
                                    if (!choice.path("delta").path("content").asText("").isEmpty())
                                        first.compareAndSet(-1,TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-started));
                                }
                            } catch (RuntimeException ignored) { }
                        }
                    } else line.write(c);
                }
            }
            delegate.onNext(buffers);
        }
        public void onError(Throwable error) { delegate.onError(error); }
        public void onComplete() { delegate.onComplete(); }
    }
    private static String checked(String value) {
        if (value==null || value.isBlank() || value.length()>12000) throw new IllegalStateException("Invalid model output");
        return value.strip();
    }
}
