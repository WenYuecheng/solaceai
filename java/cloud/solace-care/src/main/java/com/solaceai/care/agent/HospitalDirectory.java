package com.solaceai.care.agent;

import tools.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.*;

/** Optional directory lookup. Only the explicitly supplied city is sent to the fixed provider. */
@Component
public class HospitalDirectory {
    private final String key;
    private final ObjectMapper json;
    private final URI endpoint;
    private final Duration timeout;
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2))
            .followRedirects(HttpClient.Redirect.NEVER).build();
    @org.springframework.beans.factory.annotation.Autowired
    public HospitalDirectory(ObjectMapper json,@Value("${solace.agent.amap-key:}") String key) {
        this(json,key,URI.create("https://restapi.amap.com/v3/place/text"),Duration.ofSeconds(5));
    }
    HospitalDirectory(ObjectMapper json,String key,URI endpoint,Duration timeout) {
        this.json=json; this.key=key; this.endpoint=endpoint; this.timeout=timeout;
    }
    public boolean enabled() { return key!=null && !key.isBlank(); }
    public String search(String city) {
        if (!enabled() || !city.matches("[\\p{IsHan}]{2,12}")) throw new IllegalArgumentException("Explicit city required");
        String url=endpoint+"?keywords="+enc("心理咨询")
                +"&city="+enc(city)+"&citylimit=true&offset=3&page=1&key="+enc(key);
        try {
            var response=http.send(HttpRequest.newBuilder(URI.create(url)).timeout(timeout).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            if (response.statusCode()!=200 || response.body().length()>100000) throw new IllegalStateException("Directory unavailable");
            var root=json.readTree(response.body());
            if (!"1".equals(root.path("status").asText())) throw new IllegalStateException("Directory unavailable");
            List<String> results=new ArrayList<>();
            for (var poi:root.path("pois")) {
                String name=poi.path("name").asText(""), address=poi.path("address").asText("");
                if (!name.isBlank()) results.add(name.substring(0,Math.min(100,name.length()))+" "+address.substring(0,Math.min(150,address.length())));
                if (results.size()==3) break;
            }
            return String.join("\n",results);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt(); throw new IllegalStateException("Directory interrupted");
        } catch (Exception e) { throw new IllegalStateException("Directory unavailable"); }
    }
    private static String enc(String s) { return URLEncoder.encode(s,StandardCharsets.UTF_8); }
}
