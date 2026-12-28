package com.solaceai.care.agent;

import org.springframework.cloud.openfeign.FeignClient;
import org.springframework.web.bind.annotation.*;
import java.util.List;
import java.util.Map;

@FeignClient(name="solace-knowledge",contextId="careKnowledge",configuration=KnowledgeClient.Options.class)
public interface KnowledgeClient {
    class Options {
        @org.springframework.context.annotation.Bean
        public feign.Request.Options knowledgeOptions() { return new feign.Request.Options(2000,5000); }
        @org.springframework.context.annotation.Bean
        public feign.Retryer knowledgeRetryer() { return feign.Retryer.NEVER_RETRY; }
    }
    record Query(String tenantId,String query,int topK) {}
    record Hit(String id,String documentId,String text,double score,String source) {}
    record Reply(List<Hit> hits,Map<String,Object> details) {}
    @PostMapping("/internal/knowledge/search")
    Reply search(@RequestHeader("X-Solace-Internal-Secret") String secret,@RequestBody Query query);
}
