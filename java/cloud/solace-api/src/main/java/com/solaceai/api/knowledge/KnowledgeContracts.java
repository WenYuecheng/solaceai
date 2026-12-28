package com.solaceai.api.knowledge;

import java.util.List;
import java.util.Map;

public final class KnowledgeContracts {
    private KnowledgeContracts() {}
    public record Search(String tenantId, String query, int topK) {}
    public record Hit(String id, String documentId, String text, double score, String source) {}
    public record SearchResult(List<Hit> hits, Map<String,Object> details) {}
    public record Ingest(String documentId, String source, String content) {}
    public record Version(String documentId, String versionId, String source, String status, int chunkCount) {}
}
