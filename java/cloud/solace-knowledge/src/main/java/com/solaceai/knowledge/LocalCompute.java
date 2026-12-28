package com.solaceai.knowledge;

import java.net.URI;
import java.net.http.HttpClient;
import java.time.Duration;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.web.client.RestClient;
import java.util.*;
import com.solaceai.knowledge.Retrieval.*;

/** Local-only HTTP transport. Redirects and system proxies are not used. */
public class LocalCompute {
    static RestClient client(String address) {
        URI uri=URI.create(address);
        if(!"http".equals(uri.getScheme()) || !Set.of("localhost","127.0.0.1","[::1]","::1").contains(uri.getHost())
            || uri.getUserInfo()!=null || uri.getQuery()!=null || uri.getFragment()!=null)
            throw new IllegalArgumentException("Loopback HTTP address required");
        var http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(3))
            .followRedirects(HttpClient.Redirect.NEVER).proxy(new java.net.ProxySelector() {
                public List<java.net.Proxy> select(URI u) { return List.of(java.net.Proxy.NO_PROXY); }
                public void connectFailed(URI u,java.net.SocketAddress a,java.io.IOException e) {}
            }).build();
        var factory=new JdkClientHttpRequestFactory(http); factory.setReadTimeout(Duration.ofSeconds(45));
        return RestClient.builder().baseUrl(address).requestFactory(factory).build();
    }
    private final RestClient worker;
    public LocalCompute(String url) { worker=client(url); }
    public Map<?,?> health() {
        return worker.get().uri("/health").retrieve().body(Map.class);
    }
    @SuppressWarnings("unchecked")
    public Map<String,Object> post(RestClient client,String path,Object body) {
        Map<String,Object> response=client.post().uri(path).body(body).retrieve().body(Map.class);
        if(response==null) throw new IllegalStateException("Empty response");
        return response;
    }
    public record Embedding(List<?> dense,Map<?,?> sparse) {}
    public List<Embedding> embed(List<String> texts) {
        var response=post(worker,"/embed",Map.of("texts",texts));
        if(!(response.get("dense") instanceof List<?> dense) || !(response.get("sparse") instanceof List<?> sparse)
            || dense.size()!=texts.size() || sparse.size()!=texts.size()) throw new IllegalArgumentException("Invalid embedding");
        var out=new ArrayList<Embedding>();
        for(int i=0;i<texts.size();i++) {
            if(!(dense.get(i) instanceof List<?> d) || d.size()!=1024 || d.stream().anyMatch(v->!(v instanceof Number n) || !Double.isFinite(n.doubleValue()))
                || !(sparse.get(i) instanceof Map<?,?> s) || s.isEmpty()) throw new IllegalArgumentException("Invalid embedding");
            for(var e:s.entrySet()) {
                if(!e.getKey().toString().matches("[0-9]+") || !(e.getValue() instanceof Number n) || !Double.isFinite(n.doubleValue()) || n.doubleValue()<0)
                    throw new IllegalArgumentException("Invalid sparse embedding");
            }
            out.add(new Embedding(d,s));
        }
        return out;
    }
    public List<Row> rank(String query,List<Chunk> chunks) {
        var response=post(worker,"/rerank",Map.of("query",query,"texts",chunks.stream().map(Chunk::text).toList()));
        if(!(response.get("results") instanceof List<?> rows) || rows.size()!=chunks.size()) throw new IllegalArgumentException("Invalid rerank");
        var seen=new HashSet<Integer>(); var out=new ArrayList<Row>();
        for(Object value:rows) {
            if(!(value instanceof Map<?,?> row) || !(row.get("index") instanceof Number index)
                || !(row.get("relevance_score") instanceof Number score)) throw new IllegalArgumentException("Invalid rerank");
            int i=index.intValue();
            if(index.doubleValue()!=i || i<0 || i>=chunks.size() || !seen.add(i) || !Double.isFinite(score.doubleValue()))
                throw new IllegalArgumentException("Invalid rerank");
            out.add(new Row(chunks.get(i).id(),score.doubleValue()));
        }
        return out;
    }
}
