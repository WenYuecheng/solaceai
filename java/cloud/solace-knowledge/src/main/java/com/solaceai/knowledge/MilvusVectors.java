package com.solaceai.knowledge;

import java.util.*;
import org.springframework.web.client.RestClient;
import com.solaceai.knowledge.Retrieval.*;

/** Milvus v2 REST adapter. One collection per tenant, with an immutable version filter. */
public class MilvusVectors implements Vectors {
    private final RestClient milvus;
    private final LocalCompute compute;
    public MilvusVectors(String url,LocalCompute compute) { this.milvus=LocalCompute.client(url);this.compute=compute; }
    static String collection(String tenant) { return "solace_"+KnowledgeStore.digest(tenant).substring(0,32); }
    private Map<String,Object> call(String path,Map<String,?> body) {
        var response=compute.post(milvus,"/v2/vectordb/"+path,body);
        if(!(response.get("code") instanceof Number code) || code.intValue()!=0)
            throw new IllegalStateException("Milvus operation failed");
        return response;
    }
    private void ensure(String name) {
        var exists=call("collections/has",Map.of("collectionName",name));
        if(Boolean.TRUE.equals(((Map<?,?>)exists.get("data")).get("has"))) return;
        var fields=List.of(
            Map.of("fieldName","id","dataType","VarChar","isPrimary",true,"elementTypeParams",Map.of("max_length","100")),
            Map.of("fieldName","version","dataType","VarChar","elementTypeParams",Map.of("max_length","100")),
            Map.of("fieldName","dense","dataType","FloatVector","elementTypeParams",Map.of("dim","1024")),
            Map.of("fieldName","sparse","dataType","SparseFloatVector"));
        var indexes=List.of(Map.of("fieldName","dense","metricType","COSINE","indexName","dense_idx","indexType","AUTOINDEX"),
            Map.of("fieldName","sparse","metricType","IP","indexName","sparse_idx","indexType","SPARSE_INVERTED_INDEX"));
        try {
            call("collections/create",Map.of("collectionName",name,"schema",Map.of("autoId",false,"enableDynamicField",false,"fields",fields),"indexParams",indexes));
        } catch(RuntimeException e) {
            var check=call("collections/has",Map.of("collectionName",name));
            if(!Boolean.TRUE.equals(((Map<?,?>)check.get("data")).get("has"))) throw e;
        }
    }
    public void index(String tenant,String version,List<Chunk> chunks) {
        String name=collection(tenant); ensure(name);
        for(int start=0;start<chunks.size();start+=16) {
            var batch=chunks.subList(start,Math.min(start+16,chunks.size()));
            var embeddings=compute.embed(batch.stream().map(Chunk::text).toList());
            var rows=new ArrayList<Map<String,Object>>();
            for(int i=0;i<batch.size();i++) {
                var e=embeddings.get(i);
                rows.add(Map.of("id",batch.get(i).id(),"version",version,"dense",e.dense(),"sparse",e.sparse()));
            }
            call("entities/upsert",Map.of("collectionName",name,"data",rows));
        }
        call("collections/load",Map.of("collectionName",name));
    }
    static String filter(Set<String> versions) {
        if(versions.stream().anyMatch(v->!v.matches("[a-f0-9-]{36}"))) throw new IllegalArgumentException("Invalid version");
        return "version in ["+String.join(",",versions.stream().sorted().map(v->"\""+v+"\"").toList())+"]";
    }
    public List<Row> search(String tenant,Set<String> versions,String query,int limit) {
        if(versions.isEmpty()) return List.of();
        var embedding=compute.embed(List.of(query)).getFirst();
        String filter=filter(versions);
        var dense=Map.of("data",List.of(embedding.dense()),"annsField","dense","filter",filter,"limit",limit,
            "searchParams",Map.of("metricType","COSINE"));
        var sparse=Map.of("data",List.of(embedding.sparse()),"annsField","sparse","filter",filter,"limit",limit,
            "searchParams",Map.of("metricType","IP"));
        var response=call("entities/hybrid_search",Map.of("collectionName",collection(tenant),"search",List.of(dense,sparse),
            "rerank",Map.of("strategy","rrf","params",Map.of("k",60)),"limit",limit));
        if(!(response.get("data") instanceof List<?> data)) throw new IllegalArgumentException("Invalid Milvus response");
        var out=new ArrayList<Row>();
        for(Object item:data) {
            if(!(item instanceof Map<?,?> row) || row.get("id")==null || !(row.get("distance") instanceof Number score)
                || !Double.isFinite(score.doubleValue())) throw new IllegalArgumentException("Invalid Milvus hit");
            out.add(new Row(row.get("id").toString(),score.doubleValue()));
        }
        return out;
    }
    public void remove(String tenant,String version) {
        var exists=call("collections/has",Map.of("collectionName",collection(tenant)));
        if(Boolean.FALSE.equals(((Map<?,?>)exists.get("data")).get("has"))) return;
        call("entities/delete",Map.of("collectionName",collection(tenant),"filter",filter(Set.of(version))));
    }
    @Override public Map<String,Object> status(String tenant) {
        var result=new LinkedHashMap<String,Object>();
        result.put("backend","milvus_bge");
        result.put("workerHealthy",false);result.put("rerankerLoaded",false);
        result.put("vectorHealthy",false);result.put("vectorAvailable",false);result.put("vectorChunks",0);
        try {
            var health=compute.health();
            boolean healthy=health!=null && "solaceai-local-bge".equals(health.get("service")) && "UP".equals(health.get("status"));
            result.put("workerHealthy",healthy);
            result.put("rerankerLoaded",healthy && health.get("loadedModels") instanceof List<?> models && models.contains("reranker"));
        } catch(RuntimeException ignored) {}
        try {
            var exists=call("collections/has",Map.of("collectionName",collection(tenant)));
            boolean present=Boolean.TRUE.equals(((Map<?,?>)exists.get("data")).get("has"));
            result.put("vectorHealthy",true);
            if(present) {
                var stats=call("collections/get_stats",Map.of("collectionName",collection(tenant)));
                if(stats.get("data") instanceof Map<?,?> data && data.get("rowCount")!=null)
                    result.put("vectorChunks",Long.parseLong(data.get("rowCount").toString()));
                result.put("vectorAvailable",Boolean.TRUE.equals(result.get("workerHealthy")));
            }
        } catch(RuntimeException ignored) {}
        return result;
    }
}
