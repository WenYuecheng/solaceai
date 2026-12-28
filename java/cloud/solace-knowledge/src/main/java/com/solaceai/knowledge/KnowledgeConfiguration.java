package com.solaceai.knowledge;

import org.springframework.context.annotation.*;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.support.TransactionTemplate;
import tools.jackson.databind.ObjectMapper;

@Configuration
@Profile({"test","p3"})
@ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class KnowledgeConfiguration {
    @Bean LocalCompute compute(@Value("${solace.knowledge.worker-url}") String url) { return new LocalCompute(url); }
    @Bean MilvusVectors vectors(@Value("${solace.knowledge.milvus-url}") String url,LocalCompute c) { return new MilvusVectors(url,c); }
    @Bean KnowledgeStore store(JdbcTemplate db,TransactionTemplate tx,MilvusVectors vectors,LocalCompute c) {
        return new KnowledgeStore(db,tx,vectors,c::rank);
    }
    @Bean DoclingParser parser(@Value("${solace.knowledge.docling-python:}") String python,
        @Value("${solace.knowledge.docling-root:}") String root,ObjectMapper json) {
        return new DoclingParser(python,root,json);
    }
}
