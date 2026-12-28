package com.solaceai.knowledge;

import java.util.*;
import java.util.regex.Pattern;
import com.solaceai.api.knowledge.KnowledgeContracts.Hit;

/** Python offline profile uses Milvus fused ranking alone on success, BM25 on failure. */
public final class Retrieval {
    private Retrieval() {}
    public record Chunk(String id,String documentId,String source,String text,String parentId,String parentText) {}
    public record Row(String id,double score) {}
    public interface Vectors {
        void index(String tenant,String version,List<Chunk> chunks);
        List<Row> search(String tenant,Set<String> versions,String query,int limit);
        void remove(String tenant,String version);
        default Map<String,Object> status(String tenant) {
            return Map.of("backend","milvus_bge","workerHealthy",false,"vectorHealthy",false,
                "vectorAvailable",false,"rerankerLoaded",false);
        }
    }
    public interface Reranker { List<Row> rank(String query,List<Chunk> candidates); }
    private static final Pattern TOKENS=Pattern.compile("[a-z0-9_]+|[\\u4e00-\\u9fff]");
    public static List<String> tokens(String text) {
        var out=new ArrayList<String>(); String lower=text.toLowerCase(Locale.ROOT);
        var m=TOKENS.matcher(lower); while(m.find()) out.add(m.group());
        var compact=new StringBuilder();
        for(char c:lower.toCharArray()) if(c>='\u4e00' && c<='\u9fff') compact.append(c);
        for(int i=0;i+1<compact.length();i++) out.add(compact.substring(i,i+2));
        return out;
    }
    private static Map<String,Integer> counts(List<String> tokens) {
        var m=new HashMap<String,Integer>(); tokens.forEach(t->m.merge(t,1,Integer::sum)); return m;
    }
    public static List<Row> bm25(String query,List<Chunk> chunks,int limit) {
        var q=counts(tokens(query)); var docs=new ArrayList<Map<String,Integer>>();
        var df=new HashMap<String,Integer>(); double total=0;
        for(var c:chunks) {
            var ts=tokens(c.text()); total+=ts.size();var m=counts(ts);docs.add(m);
            m.keySet().forEach(t->df.merge(t,1,Integer::sum));
        }
        if(chunks.isEmpty() || q.isEmpty()) return List.of();
        double avg=total/chunks.size(); if(avg==0) avg=1;
        var rows=new ArrayList<Row>();
        for(int i=0;i<docs.size();i++) {
            var d=docs.get(i); int len=d.values().stream().mapToInt(Integer::intValue).sum(); double score=0;
            for(var term:q.entrySet()) {
                int tf=d.getOrDefault(term.getKey(),0); if(tf==0) continue;
                int n=df.get(term.getKey());
                double idf=Math.log(1+(chunks.size()-n+0.5)/(n+0.5));
                score+=idf*(1+Math.log(term.getValue()))*tf*2.5/(tf+1.5*(0.25+0.75*len/avg));
            }
            if(score>0) rows.add(new Row(chunks.get(i).id(),score));
        }
        return rows.stream().sorted(order()).limit(limit).toList();
    }
    public static Comparator<Row> order() {
        return Comparator.comparingDouble(Row::score).reversed().thenComparing(Row::id);
    }
    public static List<Row> rrf(List<List<Row>> lanes,int k) {
        var scores=new HashMap<String,Double>();
        for(var lane:lanes) {
            var seen=new HashSet<String>(); int rank=0;
            for(var row:lane) if(seen.add(row.id())) scores.merge(row.id(),1.0/(Math.max(1,k)+ ++rank),Double::sum);
        }
        return scores.entrySet().stream().map(e->new Row(e.getKey(),e.getValue())).sorted(order()).toList();
    }
    private static double keyword(String query,String content) {
        String[] terms=query.toLowerCase(Locale.ROOT).split("[\\s，。！？、；：,.!?;:]+");
        String lower=content.toLowerCase(Locale.ROOT); int n=0,matched=0;
        for(String t:terms) if(t.length()>=2) { n++; if(lower.contains(t)) matched++; }
        return n==0?0:(double)matched/n;
    }
    public static double lexical(String query,String content,double base) {
        var a=counts(tokens(query)); var b=counts(tokens(content));
        double dot=0,an=0,bn=0;int overlap=0;
        for(var e:a.entrySet()) {
            dot+=e.getValue()*b.getOrDefault(e.getKey(),0);an+=Math.pow(e.getValue(),2);
            if(b.containsKey(e.getKey())) overlap++;
        }
        for(int v:b.values()) bn+=Math.pow(v,2);
        double cosine=an==0 || bn==0?0:dot/Math.sqrt(an*bn);
        double key=keyword(query,content), coverage=a.isEmpty()?0:(double)overlap/a.size();
        String q=query.toLowerCase(Locale.ROOT).replaceAll("\\s+","");
        String c=content.toLowerCase(Locale.ROOT).replaceAll("\\s+","");
        double phrase=q.isEmpty()?0:c.contains(q)?1:key;
        return base*.55+(cosine*.75+key*.25)*.25+coverage*.15+phrase*.05;
    }
    public static Map<String,Object> detail(String channel,String method,List<Row> rows,Map<String,Chunk> chunks) {
        var candidates=new ArrayList<Map<String,Object>>();
        for(var row:rows) {
            var c=chunks.get(row.id()); if(c==null || !Double.isFinite(row.score()) || candidates.size()>=100) continue;
            candidates.add(Map.of("rank",candidates.size()+1,"chunkId",c.id(),"source",c.source(),
                "content",c.text().substring(0,Math.min(600,c.text().length())),"score",row.score()));
        }
        return Map.of("channel",channel,"method",method,"queryIndex",1,"total",candidates.size(),"candidates",candidates);
    }
}
