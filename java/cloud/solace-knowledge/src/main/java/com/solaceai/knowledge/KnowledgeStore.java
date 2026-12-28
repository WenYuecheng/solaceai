package com.solaceai.knowledge;

import java.util.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import com.solaceai.api.knowledge.KnowledgeContracts.*;
import com.solaceai.knowledge.Retrieval.*;

public class KnowledgeStore {
    private final JdbcTemplate db;
    private final TransactionTemplate tx;
    private final Vectors vectors;
    private final Reranker reranker;
    public KnowledgeStore(JdbcTemplate db,TransactionTemplate tx,Vectors vectors,Reranker reranker) {
        this.db=db;this.tx=tx;this.vectors=vectors;this.reranker=reranker;
    }
    static String id() { return UUID.randomUUID().toString(); }
    static String digest(String s) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8))); }
        catch(Exception e) { throw new IllegalStateException(e); }
    }
    static void valid(boolean ok) { if(!ok) throw new ResponseStatusException(HttpStatus.BAD_REQUEST); }
    static void conflict() { throw new ResponseStatusException(HttpStatus.CONFLICT); }
    static void missing() { throw new ResponseStatusException(HttpStatus.NOT_FOUND); }
    public Version ingest(String tenant,Ingest input) {
        valid(input!=null && input.source()!=null && !input.source().isBlank() && input.source().length()<=240
            && input.content()!=null && !input.content().isBlank() && input.content().length()<=1_000_000);
        requireSpace(tenant);
        String doc=input.documentId()==null || input.documentId().isBlank()?id():input.documentId();
        valid(doc.length()<=100);
        String ver=id();
        valid(!chunks(doc,ver,input.source(),input.content()).isEmpty());
        tx.executeWithoutResult(s->{
            var rows=db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? and deleted=false for update",Long.class,tenant,doc);
            long generation;
            if(rows.isEmpty()) {
                if(input.documentId()!=null && !input.documentId().isBlank()) missing();
                db.update("insert into knowledge_document(tenant_id,document_id,source,generation) values(?,?,?,0)",tenant,doc,input.source());
                generation=0;
            } else generation=rows.getFirst();
            db.update("insert into knowledge_version(tenant_id,version_id,document_id,source,content,digest,status,base_generation,created_ms) values(?,?,?,?,?,?,'BUILDING',?,?)",
                tenant,ver,doc,input.source(),input.content(),digest(input.content()),generation,System.currentTimeMillis());
        });
        return build(tenant,ver,true);
    }
    record VersionData(String doc,String source,String content,String digest,String status,long generation) {}
    VersionData version(String tenant,String ver) {
        var rows=db.query("select * from knowledge_version where tenant_id=? and version_id=?",
            (r,n)->new VersionData(r.getString("document_id"),r.getString("source"),r.getString("content"),
                r.getString("digest"),r.getString("status"),r.getLong("base_generation")),tenant,ver);
        if(rows.isEmpty()) missing(); return rows.getFirst();
    }
    public Version retry(String tenant,String ver) {
        requireSpace(tenant);
        // Allocate a fresh namespace while holding the document lock. A failed
        // older request must never replace a newer publication.
        String next=id();
        tx.executeWithoutResult(s->{
            var v=version(tenant,ver);
            var generations=db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? and deleted=false for update",
                Long.class,tenant,v.doc());
            if(generations.isEmpty()) missing();
            v=version(tenant,ver);
            if(!"FAILED".equals(v.status()) || generations.getFirst()!=v.generation()) conflict();
            db.update("insert into knowledge_version(tenant_id,version_id,document_id,source,content,digest,status,base_generation,created_ms) values(?,?,?,?,?,?,'BUILDING',?,?)",
                tenant,next,v.doc(),v.source(),v.content(),v.digest(),v.generation(),System.currentTimeMillis());
        });
        return build(tenant,next,true);
    }
    public int rebuild(String tenant) {
        requireSpace(tenant);
        var active=db.queryForList("select active_version from knowledge_document where tenant_id=? and deleted=false and active_version is not null order by document_id",String.class,tenant);
        var staged=new ArrayList<Version>();
        try {
        for(String old:active) {
            var v=version(tenant,old); String next=id();
            tx.executeWithoutResult(s->{
                var generations=db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? and active_version=? for update",
                    Long.class,tenant,v.doc(),old);
                if(generations.isEmpty()) conflict();
                db.update("insert into knowledge_version(tenant_id,version_id,document_id,source,content,digest,status,base_generation,created_ms) values(?,?,?,?,?,?,'BUILDING',?,?)",
                    tenant,next,v.doc(),v.source(),v.content(),v.digest(),generations.getFirst(),System.currentTimeMillis());
            });
            staged.add(build(tenant,next,false));
        }
        tx.executeWithoutResult(s->{
            for(var item:staged) {
                var v=version(tenant,item.versionId());
                if(!"READY".equals(v.status())) conflict();
                if(db.update("update knowledge_document set active_version=?,generation=generation+1 where tenant_id=? and document_id=? and generation=? and deleted=false",
                    item.versionId(),tenant,v.doc(),v.generation())!=1) conflict();
                db.update("update knowledge_version set status='ACTIVE' where tenant_id=? and version_id=?",tenant,item.versionId());
            }
        });

        } catch(RuntimeException e) {
            for(var item:staged) {
                int changed=db.update("update knowledge_version set status='FAILED' where tenant_id=? and version_id=? and status='READY'",tenant,item.versionId());
                if(changed==1) try { vectors.remove(tenant,item.versionId()); } catch(RuntimeException ignored) {}
            }
            throw e;
        }
        return staged.stream().mapToInt(Version::chunkCount).sum();
    }
    private Version build(String tenant,String ver,boolean publish) {
        var v=version(tenant,ver);
        if(!digest(v.content()).equals(v.digest())) throw new IllegalStateException("Digest mismatch");
        var chunks=chunks(v.doc(),ver,v.source(),v.content());
        try {
            vectors.index(tenant,ver,chunks);
            tx.executeWithoutResult(s->{
                db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? for update",Long.class,tenant,v.doc());
                var status=db.queryForList("select status from knowledge_version where tenant_id=? and version_id=? for update",String.class,tenant,ver);
                if(status.isEmpty() || !"BUILDING".equals(status.getFirst())) conflict();
                db.update("delete from knowledge_chunk_v2 where tenant_id=? and version_id=?",tenant,ver);
                for(int i=0;i<chunks.size();i++) {
                    var c=chunks.get(i);
                    db.update("insert into knowledge_chunk_v2(tenant_id,version_id,chunk_id,ordinal_no,parent_id,parent_content,content) values(?,?,?,?,?,?,?)",
                        tenant,ver,c.id(),i,c.parentId(),c.parentText(),c.text());
                }
                if(publish) {
                    int changed=db.update("update knowledge_document set active_version=?,source=?,generation=generation+1 where tenant_id=? and document_id=? and generation=? and deleted=false",
                        ver,v.source(),tenant,v.doc(),v.generation());
                    if(changed!=1) conflict();
                }
                db.update("update knowledge_version set status=?,chunk_count=? where tenant_id=? and version_id=?",
                    publish?"ACTIVE":"READY",chunks.size(),tenant,ver);
            });
        } catch(RuntimeException e) {
            db.update("update knowledge_version set status='FAILED' where tenant_id=? and version_id=? and status='BUILDING'",tenant,ver);
            try { vectors.remove(tenant,ver); } catch(RuntimeException ignored) {}
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Index build failed");
        }
        return new Version(v.doc(),ver,v.source(),publish?"ACTIVE":"READY",chunks.size());
    }
    public Version activate(String tenant,String ver) {
        requireSpace(tenant);
        return tx.execute(s->{
            var v=version(tenant,ver);
            var locks=db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? and deleted=false for update",Long.class,tenant,v.doc());
            if(locks.isEmpty()) missing();
            v=version(tenant,ver);
            if(!Set.of("ACTIVE","READY").contains(v.status())) conflict();
            int count=db.queryForObject("select count(*) from knowledge_chunk_v2 where tenant_id=? and version_id=?",Integer.class,tenant,ver);
            if(count==0) conflict();
            if("READY".equals(v.status()) && locks.getFirst()!=v.generation()) conflict();
            if(db.update("update knowledge_document set active_version=?,source=?,generation=generation+1 where tenant_id=? and document_id=? and generation=? and deleted=false",
                ver,v.source(),tenant,v.doc(),locks.getFirst())!=1) conflict();
            db.update("update knowledge_version set status='ACTIVE' where tenant_id=? and version_id=?",tenant,ver);
            return new Version(v.doc(),ver,v.source(),"ACTIVE",count);
        });
    }
    public void rollback(String tenant,String ver) {
        requireSpace(tenant);
        tx.executeWithoutResult(s->{
            var v=version(tenant,ver);
            var rows=db.queryForList("select generation from knowledge_document where tenant_id=? and document_id=? and deleted=false for update",Long.class,tenant,v.doc());
            if(rows.isEmpty()) missing();
            v=version(tenant,ver);
            if(!"ACTIVE".equals(v.status())) conflict();
            if(db.update("update knowledge_document set active_version=?,source=?,generation=generation+1 where tenant_id=? and document_id=? and generation=? and deleted=false",
                ver,v.source(),tenant,v.doc(),rows.getFirst())!=1) conflict();
        });
    }
    public List<Map<String,Object>> documents(String tenant) {
        requireSpace(tenant);
        return db.queryForList("""
            select v.document_id,v.version_id,v.source,
              case when v.status='ACTIVE' and d.active_version=v.version_id then 'ACTIVE'
                   when v.status='ACTIVE' then 'HISTORICAL' else v.status end as status,
              v.chunk_count,v.chunk_count as chunks,v.version_id as version
            from knowledge_version v join knowledge_document d
              on d.tenant_id=v.tenant_id and d.document_id=v.document_id
            where v.tenant_id=? and d.deleted=false and v.status<>'DELETED'
            order by v.document_id,v.created_ms,v.version_id
            """,tenant);
    }
    public List<Map<String,Object>> content(String tenant,String doc,int offset) {
        requireSpace(tenant);valid(offset>=0);
        var active=db.queryForList("select active_version from knowledge_document where tenant_id=? and document_id=? and deleted=false and active_version is not null",
            String.class,tenant,doc);
        if(active.isEmpty()) missing();
        return db.queryForList("""
            select c.chunk_id,c.chunk_id as id,c.content,c.parent_id from knowledge_chunk_v2 c
            join knowledge_document d on d.tenant_id=c.tenant_id and d.active_version=c.version_id
            where d.tenant_id=? and d.document_id=? and d.deleted=false
            order by c.ordinal_no limit 50 offset ?
            """,tenant,doc,offset);
    }
    public int delete(String tenant,String doc) {
        requireSpace(tenant);
        var pending=tx.execute(s->{
            if(db.update("update knowledge_document set active_version=null,deleted=true,generation=generation+1 where tenant_id=? and document_id=?",tenant,doc)!=1) missing();
            if(db.queryForObject("select count(*) from knowledge_version where tenant_id=? and document_id=? and status='BUILDING'",Integer.class,tenant,doc)>0) conflict();
            db.update("update knowledge_version set status='DELETE_PENDING' where tenant_id=? and document_id=? and status<>'DELETED'",tenant,doc);
            return db.queryForList("select version_id from knowledge_version where tenant_id=? and document_id=? and status='DELETE_PENDING'",String.class,tenant,doc);
        });
        int count=0;
        for(String version:pending) count+=finishCleanup(tenant,version);
        return count;
    }
    public int contentCount(String tenant,String doc) {
        requireSpace(tenant);
        return db.queryForObject("""
            select count(*) from knowledge_chunk_v2 c join knowledge_document d
            on d.tenant_id=c.tenant_id and d.active_version=c.version_id
            where d.tenant_id=? and d.document_id=? and d.deleted=false
            """,Integer.class,tenant,doc);
    }
    /** Remove an inactive version. A failed vector operation leaves a retryable tombstone. */
    public int cleanup(String tenant,String ver) {
        requireSpace(tenant);
        tx.executeWithoutResult(s->{
            var v=version(tenant,ver);
            var docs=db.queryForList("select active_version from knowledge_document where tenant_id=? and document_id=? for update",
                String.class,tenant,v.doc());
            if(docs.isEmpty()) missing();
            v=version(tenant,ver);
            if(ver.equals(docs.getFirst()) || !Set.of("ACTIVE","READY","FAILED","DELETE_PENDING").contains(v.status())) conflict();
            db.update("update knowledge_version set status='DELETE_PENDING' where tenant_id=? and version_id=?",tenant,ver);
        });
        return finishCleanup(tenant,ver);
    }
    private int finishCleanup(String tenant,String ver) {
        int count=db.queryForObject("select count(*) from knowledge_chunk_v2 where tenant_id=? and version_id=?",Integer.class,tenant,ver);
        try { vectors.remove(tenant,ver); }
        catch(RuntimeException e) { throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Vector deletion remains pending",e); }
        tx.executeWithoutResult(s->{
            db.update("delete from knowledge_chunk_v2 where tenant_id=? and version_id=?",tenant,ver);
            db.update("update knowledge_version set status='DELETED',chunk_count=0,content='' where tenant_id=? and version_id=? and status='DELETE_PENDING'",tenant,ver);
        });
        return count;
    }
    public Map<String,Object> status(String tenant) {
        requireSpace(tenant);
        var result=new LinkedHashMap<String,Object>(vectors.status(tenant));
        int chunks=db.queryForObject("""
            select count(*) from knowledge_chunk_v2 c join knowledge_document d
            on c.tenant_id=d.tenant_id and c.version_id=d.active_version
            where d.tenant_id=? and d.deleted=false
            """,Integer.class,tenant);
        result.put("databaseChunks",chunks);
        result.put("activeChunks",chunks);
        result.put("versions",db.queryForObject("select count(*) from knowledge_version where tenant_id=?",Integer.class,tenant));
        return result;
    }
    public record BackupDocument(String documentId,String source,String content,String digest) {}
    public record Backup(String format,String tenantId,List<BackupDocument> documents,String signature) {}
    /** Logical backup of currently published documents. Historical versions and vectors are excluded. */
    public Backup backup(String tenant) {
        requireSpace(tenant);
        var docs=db.query("""
            select d.document_id,v.source,v.content,v.digest from knowledge_document d
            join knowledge_version v on v.tenant_id=d.tenant_id and v.version_id=d.active_version
            where d.tenant_id=? and d.deleted=false order by d.document_id limit 1001
            """,(r,n)->new BackupDocument(r.getString(1),r.getString(2),r.getString(3),r.getString(4)),tenant);
        if(docs.size()>1000 || docs.stream().mapToLong(d->d.content().length()).sum()>20_000_000)
            throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE,"Knowledge backup exceeds supported size");
        return new Backup("solace-knowledge-active-v1",tenant,docs,null);
    }
    static String canonical(Backup b) {
        var out=new StringBuilder();
        appendField(out,b.format());appendField(out,b.tenantId());
        for(var d:b.documents()) {
            appendField(out,d.documentId());appendField(out,d.source());
            appendField(out,d.content());appendField(out,d.digest());
        }
        return out.toString();
    }
    private static void appendField(StringBuilder out,String value) {
        if(value==null) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        out.append(value.length()).append(':').append(value);
    }
    /** Restore into unused or fully deleted document IDs. Publication of the batch is atomic. */
    public Map<String,Object> restore(String tenant,Backup backup) {
        requireSpace(tenant);
        valid(backup!=null && "solace-knowledge-active-v1".equals(backup.format()) && tenant.equals(backup.tenantId())
            && backup.documents()!=null && backup.documents().size()<=1000);
        var ids=new HashSet<String>(); long length=0;
        for(var d:backup.documents()) {
            valid(d!=null && d.documentId()!=null && !d.documentId().isBlank() && d.documentId().length()<=100
                && ids.add(d.documentId()) && d.source()!=null && !d.source().isBlank() && d.source().length()<=240
                && d.content()!=null && !d.content().isBlank() && d.content().length()<=1_000_000
                && digest(d.content()).equals(d.digest()));
            length+=d.content().length();
        }
        valid(length<=20_000_000);
        var versions=new LinkedHashMap<String,String>();
        var generations=new HashMap<String,Long>();
        tx.executeWithoutResult(s->{
            for(var d:backup.documents()) {
                var existing=db.query("select generation,deleted from knowledge_document where tenant_id=? and document_id=? for update",
                    (r,n)->new long[]{r.getLong(1),r.getBoolean(2)?1:0},tenant,d.documentId());
                long generation=0;
                if(existing.isEmpty()) {
                    db.update("insert into knowledge_document(tenant_id,document_id,source,generation) values(?,?,?,0)",tenant,d.documentId(),d.source());
                } else {
                    if(existing.getFirst()[1]!=1 || db.queryForObject("""
                        select count(*) from knowledge_version where tenant_id=? and document_id=? and status<>'DELETED'
                        """,Integer.class,tenant,d.documentId())!=0) conflict();
                    generation=existing.getFirst()[0];
                }
                generations.put(d.documentId(),generation);
                String ver=id();versions.put(d.documentId(),ver);
                db.update("insert into knowledge_version(tenant_id,version_id,document_id,source,content,digest,status,base_generation,created_ms) values(?,?,?,?,?,?,'BUILDING',?,?)",
                    tenant,ver,d.documentId(),d.source(),d.content(),d.digest(),generation,System.currentTimeMillis());
            }
        });
        try {
            for(String ver:versions.values()) build(tenant,ver,false);
            tx.executeWithoutResult(s->{
                for(var e:versions.entrySet()) {
                    var v=version(tenant,e.getValue());
                    if(!"READY".equals(v.status())) conflict();
                    if(db.update("update knowledge_document set active_version=?,source=?,deleted=false,generation=generation+1 where tenant_id=? and document_id=? and generation=? and active_version is null",
                        e.getValue(),v.source(),tenant,e.getKey(),generations.get(e.getKey()))!=1) conflict();
                    db.update("update knowledge_version set status='ACTIVE' where tenant_id=? and version_id=?",tenant,e.getValue());
                }
            });
        } catch(RuntimeException e) {
            for(String ver:versions.values()) {
                db.update("update knowledge_version set status='FAILED' where tenant_id=? and version_id=? and status in ('READY','BUILDING')",tenant,ver);
            }
            throw e;
        }
        return Map.of("restoredDocuments",versions.size());
    }
    public static List<Chunk> chunks(String doc,String ver,String source,String text) {
        var result=new ArrayList<Chunk>();var paragraph=new StringBuilder();boolean fenced=false;
        var headings=new TreeMap<Integer,String>();int ordinal=0;
        for(String line:(text+"\n").split("\n",-1)) {
            boolean fence=line.stripLeading().startsWith("```");
            if(fence) fenced=!fenced;
            var heading=java.util.regex.Pattern.compile("^(#{1,6})\\s+(.+?)\\s*#*$").matcher(line);
            boolean isHeading=!fenced && heading.matches();
            if(isHeading || (!fenced && line.isBlank())) {
                if(!paragraph.isEmpty()) {
                    ordinal=appendParagraph(result,doc,ver,source,paragraph.toString().strip(),ordinal);
                    paragraph.setLength(0);
                }
                if(isHeading) {
                    int level=heading.group(1).length();headings.tailMap(level,true).clear();headings.put(level,heading.group(2));
                }
            } else {
                if(!paragraph.isEmpty()) paragraph.append('\n');paragraph.append(line);
            }
        }
        if(!paragraph.isEmpty()) appendParagraph(result,doc,ver,source,paragraph.toString().strip(),ordinal);
        return result;
    }
    private static int appendParagraph(List<Chunk> result,String doc,String ver,String source,String paragraph,int ordinal) {
        int start=0;
        while(start<paragraph.length()) {
            int end=Math.min(start+1200,paragraph.length());
            if(end<paragraph.length()) {
                int boundary=-1;
                for(char mark:new char[]{'。','！','？','\n'}) {
                    int at=paragraph.lastIndexOf(mark,end-1);
                    if(at>=start+600) boundary=Math.max(boundary,at);
                }
                if(boundary>=0) end=boundary+1;
            }
            String parent=paragraph.substring(start,end);
            String pid=digest(doc+":"+ver+":"+ordinal++);
            for(int i=0;i<parent.length();i+=448) {
                result.add(new Chunk(digest(pid+":"+i),doc,source,parent.substring(i,Math.min(i+512,parent.length())),pid,parent));
                if(i+512>=parent.length()) break;
            }
            start=end;
        }
        return ordinal;
    }
    public void requireSpace(String tenant) {
        Integer n=db.queryForObject("select count(*) from knowledge_space where tenant_id=? and state='PREPARED'",Integer.class,tenant);
        if(n==null || n!=1) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
    }
    public SearchResult internalSearch(Search request) {
        var result=search(request,true);
        var details=new LinkedHashMap<String,Object>(result.details());
        Object raw=details.get("retrievalDetails");
        if(raw instanceof List<?> groups) {
            var clean=new ArrayList<Map<String,Object>>();
            for(Object item:groups) if(item instanceof Map<?,?> group && group.get("candidates") instanceof List<?> rows) {
                var copy=new LinkedHashMap<String,Object>();
                group.forEach((k,v)->copy.put(k.toString(),v));
                var candidates=new ArrayList<Map<String,Object>>();
                for(Object row:rows) if(row instanceof Map<?,?> fields) {
                    var candidate=new LinkedHashMap<String,Object>();
                    fields.forEach((k,v)->{if(!"content".equals(k)) candidate.put(k.toString(),v);});
                    candidates.add(candidate);
                }
                copy.put("candidates",candidates);clean.add(copy);
            }
            details.put("retrievalDetails",clean);
        }
        return new SearchResult(result.hits(),details);
    }
    public SearchResult search(Search request,boolean details) {
        valid(request!=null && request.tenantId()!=null && request.query()!=null && !request.query().isBlank()
            && request.query().length()<=10000 && request.topK()>=1 && request.topK()<=20);
        String tenant=request.tenantId(),query=request.query();
        requireSpace(tenant);
        var active=db.queryForList("select active_version from knowledge_document where tenant_id=? and deleted=false and active_version is not null",String.class,tenant);
        Set<String> versions=new HashSet<>(active);
        if(versions.isEmpty()) return new SearchResult(List.of(),Map.of());
        var all=new LinkedHashMap<String,Chunk>();
        for(String ver:versions) {
            var v=version(tenant,ver);
            db.query("select * from knowledge_chunk_v2 where tenant_id=? and version_id=? order by ordinal_no",r->{
                var c=new Chunk(r.getString("chunk_id"),v.doc(),v.source(),r.getString("content"),r.getString("parent_id"),r.getString("parent_content"));
                all.put(c.id(),c);
            },tenant,ver);
        }
        var reasons=new ArrayList<String>(); var groups=new ArrayList<Map<String,Object>>();
        List<Row> lane;
        try {
            lane=vectors.search(tenant,versions,query,20).stream().filter(r->all.containsKey(r.id()) && Double.isFinite(r.score())).distinct().toList();
            if(lane.isEmpty()) { reasons.add("milvus_no_results"); lane=Retrieval.bm25(query,new ArrayList<>(all.values()),20); groups.add(Retrieval.detail("bm25","bm25",lane,all)); }
            else groups.add(Retrieval.detail("milvus_rrf","rrf",lane,all));
        } catch(RuntimeException e) {
            reasons.add("milvus_bge_failed"); lane=Retrieval.bm25(query,new ArrayList<>(all.values()),20);
            groups.add(Retrieval.detail("bm25","bm25",lane,all));
        }
        var fused=Retrieval.rrf(List.of(lane),60).stream().limit(10).toList();
        var fusionScores=new HashMap<String,Double>();
        fused.forEach(r->fusionScores.put(r.id(),r.score()));
        Comparator<Row> rankOrder=Comparator.comparingDouble(Row::score).reversed()
            .thenComparing(Comparator.comparingDouble((Row r)->fusionScores.getOrDefault(r.id(),0.0)).reversed())
            .thenComparing(Row::id);
        groups.add(Retrieval.detail("rrf","rrf",fused,all));
        List<Row> ranked=fused;
        if(!fused.isEmpty()) {
            try {
                var candidates=fused.stream().map(r->all.get(r.id())).toList();
                var scored=reranker.rank(query,candidates);
                var expected=new HashSet<>(fused.stream().map(Row::id).toList());
                if(scored.size()!=expected.size() || scored.stream().anyMatch(r->!Double.isFinite(r.score()) || !expected.remove(r.id()))) throw new IllegalArgumentException();
                ranked=scored.stream().sorted(rankOrder).toList();
                groups.add(Retrieval.detail("rerank","local_cross_encoder",ranked,all));
            } catch(RuntimeException e) {
                reasons.add("semantic_rerank_failed");
                ranked=fused.stream().map(r->new Row(r.id(),Retrieval.lexical(query,all.get(r.id()).text(),r.score())))
                    .sorted(rankOrder).toList();
                groups.add(Retrieval.detail("rerank","lexical",ranked,all));
            }
        }
        var hits=new ArrayList<Hit>(); var parents=new HashSet<String>(); int budget=2000;
        for(var r:ranked) {
            var c=all.get(r.id()); if(!parents.add(c.parentId())) continue;
            String text=c.parentText();
            while(text.getBytes(StandardCharsets.UTF_8).length>budget && !text.isEmpty())
                text=text.substring(0,text.offsetByCodePoints(text.length(),-1));
            if(text.isEmpty()) break;
            budget-=text.getBytes(StandardCharsets.UTF_8).length;
            hits.add(new Hit(c.id(),c.documentId(),text,r.score(),c.source()));
            if(hits.size()>=request.topK()) break;
        }
        var info=new LinkedHashMap<String,Object>(); info.put("degradedReasons",reasons);
        if(details) info.put("retrievalDetails",groups);
        return new SearchResult(hits,info);
    }
}
