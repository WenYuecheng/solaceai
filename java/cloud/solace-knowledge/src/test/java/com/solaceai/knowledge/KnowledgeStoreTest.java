package com.solaceai.knowledge;

import com.solaceai.api.knowledge.KnowledgeContracts.*;
import com.solaceai.knowledge.Retrieval.*;
import org.junit.jupiter.api.*;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.*;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;
import java.util.concurrent.*;
import static org.junit.jupiter.api.Assertions.*;

class KnowledgeStoreTest {
    JdbcTemplate db; TransactionTemplate tx; Fake vectors; KnowledgeStore store;
    static class Fake implements Vectors {
        final Map<String,List<Chunk>> indices=new ConcurrentHashMap<>();
        volatile boolean fail, foreign, failRemove;
        volatile CountDownLatch entered,release;
        public void index(String tenant,String version,List<Chunk> chunks) {
            if(entered!=null) {
                entered.countDown();
                try { if(!release.await(10,TimeUnit.SECONDS)) throw new IllegalStateException(); }
                catch(InterruptedException e) { throw new IllegalStateException(e); }
            }
            if(fail) throw new IllegalStateException();
            indices.put(tenant+version,List.copyOf(chunks));
        }
        public List<Row> search(String tenant,Set<String> versions,String q,int k) {
            if(fail) throw new IllegalStateException();
            var rows=new ArrayList<Row>();
            if(foreign) rows.add(new Row("foreign",99));
            for(var ver:versions) for(var c:indices.getOrDefault(tenant+ver,List.of())) rows.add(new Row(c.id(),1));
            return rows.stream().sorted(Retrieval.order()).limit(k).toList();
        }
        public void remove(String tenant,String version) {
            if(failRemove) throw new IllegalStateException();
            indices.remove(tenant+version);
        }
    }
    @BeforeEach void setup() {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";MODE=MySQL;DB_CLOSE_DELAY=-1","sa","");
        new ResourceDatabasePopulator(new ClassPathResource("db/migration/V1__knowledge.sql"),new ClassPathResource("db/migration/V2__knowledge.sql")).execute(ds);
        db=new JdbcTemplate(ds);tx=new TransactionTemplate(new DataSourceTransactionManager(ds));
        db.update("insert into knowledge_space values('a','oa','PREPARED'),('b','ob','PREPARED')");
        vectors=new Fake();
        store=new KnowledgeStore(db,tx,vectors,(q,cs)->cs.stream().map(c->new Row(c.id(),1)).toList());
    }
    Version add(String tenant,String doc,String text) { return store.ingest(tenant,new Ingest(doc,"source",text)); }
    @Test void scopedPublicationRollbackAndDeletion() {
        var first=add("a",null,"睡眠 规律");
        var b=add("b",null,"秘密 其他");
        var second=add("a",first.documentId(),"压力 调节");
        vectors.foreign=true;
        var result=store.internalSearch(new Search("a","压力",3));
        assertFalse(result.hits().isEmpty());
        assertTrue(result.hits().stream().noneMatch(h->h.documentId().equals(b.documentId())));
        assertFalse(result.details().toString().contains("content="));
        assertThrows(ResponseStatusException.class,()->store.rollback("b",first.versionId()));
        store.rollback("a",first.versionId());
        assertTrue(store.search(new Search("a","睡眠",1),false).hits().getFirst().text().contains("睡眠"));
        store.delete("a",first.documentId());
        assertTrue(store.search(new Search("a","睡眠",1),false).hits().isEmpty());
        assertThrows(ResponseStatusException.class,()->store.rollback("a",second.versionId()));
        assertThrows(ResponseStatusException.class,()->add("a",first.documentId(),"复活"));
        assertThrows(ResponseStatusException.class,()->store.search(new Search("unknown","睡眠",1),false));
    }
    @Test void projectsCurrentAndHistoricalVersionsAndHidesDeletedContent() {
        var first=add("a",null,"第一版本");
        var second=add("a",first.documentId(),"第二版本");
        var docs=store.documents("a");
        assertEquals("HISTORICAL",docs.stream().filter(r->first.versionId().equals(r.get("version_id"))).findFirst().orElseThrow().get("status"));
        assertEquals("ACTIVE",docs.stream().filter(r->second.versionId().equals(r.get("version_id"))).findFirst().orElseThrow().get("status"));
        assertTrue(store.content("a",first.documentId(),0).toString().contains("第二版本"));
        assertFalse(store.content("a",first.documentId(),0).toString().contains("第一版本"));
        assertThrows(ResponseStatusException.class,()->store.content("b",first.documentId(),0));
        store.activate("a",first.versionId());
        assertTrue(store.content("a",first.documentId(),0).toString().contains("第一版本"));
        store.delete("a",first.documentId());
        assertTrue(store.documents("a").isEmpty());
        assertThrows(ResponseStatusException.class,()->store.content("a",first.documentId(),0));
        assertThrows(ResponseStatusException.class,()->store.activate("a",second.versionId()));
    }
    @Test void failedBuildAndRebuildPreserveActive() {
        var first=add("a",null,"睡眠 规律");
        vectors.fail=true;
        assertThrows(ResponseStatusException.class,()->add("a",first.documentId(),"压力"));
        assertThrows(ResponseStatusException.class,()->store.rebuild("a"));
        assertEquals(first.versionId(),db.queryForObject("select active_version from knowledge_document where tenant_id='a'",String.class));
        var fallback=store.search(new Search("a","睡眠",1),true);
        assertFalse(fallback.hits().isEmpty());
        assertTrue(fallback.details().toString().contains("milvus_bge_failed"));
        vectors.fail=false;
        store.rebuild("a");
        assertNotEquals(first.versionId(),db.queryForObject("select active_version from knowledge_document where tenant_id='a'",String.class));
    }
    @Test void staleConcurrentBuildCannotOverwriteNewerPublication() throws Exception {
        var first=add("a",null,"初始");
        vectors.entered=new CountDownLatch(1);vectors.release=new CountDownLatch(1);
        try(var pool=Executors.newVirtualThreadPerTaskExecutor()) {
            var future=pool.submit(()->add("a",first.documentId(),"旧请求"));
            assertTrue(vectors.entered.await(5,TimeUnit.SECONDS));
            var release=vectors.release;
            vectors.entered=null;
            var newer=add("a",first.documentId(),"新请求");
            release.countDown();
            assertThrows(ExecutionException.class,()->future.get(5,TimeUnit.SECONDS));
            assertEquals(newer.versionId(),db.queryForObject("select active_version from knowledge_document where tenant_id='a'",String.class));
        }
    }
    @Test void rerankFailureUsesPythonLexicalFallback() {
        add("a",null,"睡眠 规律");
        var degraded=new KnowledgeStore(db,tx,vectors,(q,cs)->{throw new IllegalStateException();})
            .search(new Search("a","睡眠",1),true);
        assertTrue(degraded.details().toString().contains("semantic_rerank_failed"));
        assertTrue(degraded.details().toString().contains("lexical"));
    }
    @Test void pythonLexicalFixtureAndRrf() {
        var chunks=List.of(new Chunk("1","d","s","压力 睡眠 调节","p","p"),
            new Chunk("2","d","s","睡眠 睡眠 规律","p","p"),new Chunk("3","d","s","运动缓解压力","p","p"));
        var rows=Retrieval.bm25("睡眠",chunks,10);
        assertEquals(List.of("2","1"),rows.stream().map(Row::id).toList());
        assertEquals(2.01430126819601,rows.getFirst().score(),1e-12);
        assertEquals(1.4100108877372066,rows.getLast().score(),1e-12);
        assertEquals(List.of("压","力","a","睡","眠","压力","力睡","睡眠"),Retrieval.tokens("压力 A 睡眠"));
        assertEquals(2.0/61,Retrieval.rrf(List.of(List.of(new Row("x",1)),List.of(new Row("x",5))),60).getFirst().score(),1e-12);
    }
    @Test void parentChildOverlapAndFencedHeadings() {
        var chunks=KnowledgeStore.chunks("d","v","s","# 标题\n"+"甲".repeat(1000)+"\n\n```\n# code\n\n```");
        assertTrue(chunks.size()>2);
        assertEquals(chunks.getFirst().parentId(),chunks.get(1).parentId());
        assertTrue(chunks.getLast().parentText().contains("# code"));
    }
    @Test void cleanupAndDeleteKeepRetryableTombstonesOnVectorFailure() {
        var first=add("a",null,"旧版本");
        var next=add("a",first.documentId(),"新版本");
        assertThrows(ResponseStatusException.class,()->store.cleanup("a",next.versionId()));
        assertThrows(ResponseStatusException.class,()->store.cleanup("b",first.versionId()));
        vectors.failRemove=true;
        assertThrows(ResponseStatusException.class,()->store.cleanup("a",first.versionId()));
        assertEquals("DELETE_PENDING",store.version("a",first.versionId()).status());
        assertThrows(ResponseStatusException.class,()->store.rollback("a",first.versionId()));
        assertThrows(ResponseStatusException.class,()->store.delete("a",first.documentId()));
        assertTrue(store.search(new Search("a","新版本",1),false).hits().isEmpty());
        vectors.failRemove=false;
        assertTrue(store.delete("a",first.documentId())>0);
        assertEquals("DELETED",store.version("a",next.versionId()).status());
        assertTrue(vectors.indices.isEmpty());
    }
    @Test void logicalBackupRestoresOnlyIntoUnusedIdsAndRejectsCorruption() {
        var a=add("a",null,"睡眠");
        var b=add("b",null,"其他学校");
        var backup=store.backup("a");
        assertEquals(1,backup.documents().size());
        assertEquals(a.documentId(),backup.documents().getFirst().documentId());
        assertThrows(ResponseStatusException.class,()->store.restore("b",backup));
        assertThrows(ResponseStatusException.class,()->store.restore("a",backup));
        store.delete("a",a.documentId());
        assertEquals(1,store.restore("a",backup).get("restoredDocuments"));
        assertEquals(a.documentId(),store.search(new Search("a","睡眠",1),false).hits().getFirst().documentId());
        // Restore into a fresh isolated database representing the same school.
        setup();
        var d=backup.documents().getFirst();
        var bad=new KnowledgeStore.Backup(backup.format(),"a",List.of(new KnowledgeStore.BackupDocument(d.documentId(),d.source(),"篡改",d.digest())),null);
        assertThrows(ResponseStatusException.class,()->store.restore("a",bad));
        assertEquals(1,store.restore("a",backup).get("restoredDocuments"));
        assertEquals("睡眠",store.search(new Search("a","睡眠",1),false).hits().getFirst().text());
        assertTrue(store.search(new Search("b","其他学校",1),false).hits().isEmpty());
    }
    @Test void failedRestoreDoesNotPublishPartialBatch() {
        add("a",null,"第一份");add("a",null,"第二份");
        var backup=store.backup("a");setup();vectors.fail=true;
        assertThrows(ResponseStatusException.class,()->store.restore("a",backup));
        assertTrue(store.search(new Search("a","第一份",1),false).hits().isEmpty());
    }
    @Test void retryCannotReplaceNewerPublication() {
        var first=add("a",null,"初始");
        vectors.fail=true;
        assertThrows(ResponseStatusException.class,()->add("a",first.documentId(),"失败"));
        String failed=db.queryForObject("select version_id from knowledge_version where tenant_id='a' and status='FAILED'",String.class);
        vectors.fail=false;
        var next=add("a",first.documentId(),"更新");
        assertThrows(ResponseStatusException.class,()->store.retry("a",failed));
        assertEquals("更新",store.search(new Search("a","更新",1),false).hits().getFirst().text());
        assertEquals(next.versionId(),db.queryForObject("select active_version from knowledge_document where tenant_id='a'",String.class));
    }
}
