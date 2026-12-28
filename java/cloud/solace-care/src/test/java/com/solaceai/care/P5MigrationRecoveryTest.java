package com.solaceai.care;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.core.io.FileSystemResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import org.springframework.jdbc.support.JdbcTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import tools.jackson.databind.json.JsonMapper;
import java.nio.file.*;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;

/** Isolated rehearsal. The writer fence and legacy staging are test harnesses. */
class P5MigrationRecoveryTest {
    @TempDir Path temp;
    DriverManagerDataSource source(Path file) {
        return new DriverManagerDataSource("jdbc:h2:file:"+file.toAbsolutePath()+";MODE=MySQL;DATABASE_TO_LOWER=TRUE","sa","");
    }
    int count(JdbcTemplate db,String sql,Object... args) {
        return db.queryForObject(sql,Integer.class,args);
    }
    void schema(DriverManagerDataSource ds,String path) {
        new ResourceDatabasePopulator(new FileSystemResource(Path.of("../..").resolve(path).normalize())).execute(ds);
    }
    CareImport.Manifest manifest(String batch,List<CareImport.SessionRow> sessions,List<CareImport.TurnRow> turns,
            List<CareImport.MemoryRow> memories,List<CareImport.RiskRow> risks) {
        return new CareImport.Manifest(batch,Map.of("sessions",sessions.size(),"turns",turns.size(),"memories",memories.size(),
            "risks",risks.size(),"cases",0,"notes",0,"feedback",0,"audit",0),sessions,turns,memories,risks,List.of(),List.of(),List.of(),List.of());
    }
    void fenced(TransactionTemplate tx,JdbcTemplate db,String school,String owner,Runnable action) {
        tx.executeWithoutResult(s->{
            String actual=db.queryForObject("select owner_name from rehearsal_fence where school=? for update",String.class,school);
            if(!owner.equals(actual)) throw new IllegalStateException("writer fenced");
            action.run();
        });
    }
    @Test void backupRestoreMapReconcileAndFreeze() throws Exception {
        var original=source(temp.resolve("original"));
        var db0=new JdbcTemplate(original);
        new CareMigrations(original,db0).afterPropertiesSet();
        schema(original,"cloud/solace-identity/src/main/resources/db/migration/V1__identity.sql");
        schema(original,"cloud/solace-identity/src/main/resources/db/migration/V2__duty.sql");
        schema(original,"cloud/solace-knowledge/src/main/resources/db/migration/V1__knowledge.sql");
        schema(original,"cloud/solace-knowledge/src/main/resources/db/migration/V2__knowledge.sql");
        schema(original,"cloud/solace-notify/src/main/resources/schema.sql");
        db0.execute("create table legacy_map (legacy_id varchar(40) primary key, school varchar(40), member_id varchar(40))");
        db0.execute("create table legacy_memory (id bigint primary key, legacy_id varchar(40), content_text varchar(100))");
        db0.execute("create table legacy_quarantine (id bigint primary key, reason varchar(40))");
        db0.execute("create table legacy_runtime (kind varchar(30) primary key, state varchar(30))");
        db0.update("insert into legacy_runtime values ('checkpoint','RUNNING'),('cache','STALE')");
        db0.execute("create table rehearsal_fence (school varchar(40) primary key, owner_name varchar(20))");
        db0.update("insert into legacy_map values ('old-a','school-a','member-a'),('old-b','school-b','member-b')");
        db0.update("insert into legacy_memory values (1,'old-a','alpha'),(2,'old-b','beta'),(3,'unknown','unmapped')");
        db0.update("insert into rehearsal_fence values ('school-a','legacy'),('school-b','legacy')");
        db0.update("insert into identity_account values ('account','synthetic','synthetic-hash','ACTIVE')");
        db0.update("insert into identity_campus values ('school-a','camp-a','A'),('school-b','camp-b','B')");
        db0.update("insert into identity_member(member_id,tenant_id,account_id,number,campus_id,state) values ('member-a','school-a','account','001','camp-a','ACTIVE'),('member-b','school-b','account','001','camp-b','ACTIVE')");
        db0.update("insert into identity_grant(grant_id,member_id,role_name,campus_id) values ('grant-a','member-a','STUDENT','camp-a')");
        db0.update("insert into knowledge_document(tenant_id,document_id,source,generation) values ('school-a','doc-a','synthetic',0)");
        db0.update("insert into knowledge_version(tenant_id,version_id,document_id,source,content,digest,status,base_generation) values ('school-a','version-a','doc-a','synthetic','synthetic content',?,'BUILDING',0)",CareStore.hash("synthetic content"));
        db0.update("insert into notify_task(id,tenant,event_id,recipient,state,attempts,lease_until,updated_at) values ('n1','school-a','ev1','member-a','DELIVERED',1,0,1),('n2','school-a','ev2','member-a','UNKNOWN',1,0,1),('n3','school-b','ev3','member-b','PENDING',0,0,1)");
        Path backup=temp.resolve("backup.zip");
        try(var keep=original.getConnection()) {
            db0.execute("backup to '"+backup.toString().replace("'","''")+"'");
        }
        org.h2.tools.Restore.execute(backup.toString(),temp.toString(),"restored");
        var ds=source(temp.resolve("restored"));
        var db=new JdbcTemplate(ds);
        assertEquals(3,count(db,"select count(*) from notify_task"));
        assertEquals(2,count(db,"select count(*) from identity_member"));
        assertEquals(1,count(db,"select count(*) from knowledge_version"));
        var tm=new JdbcTransactionManager(ds);
        var tx=new TransactionTemplate(tm);
        var importer=new CareImport(db,tm,JsonMapper.builder().build());
        db.update("insert into legacy_quarantine select l.id,'UNKNOWN_OWNER' from legacy_memory l left join legacy_map m on m.legacy_id=l.legacy_id where m.legacy_id is null");
        assertEquals(1,count(db,"select count(*) from legacy_quarantine"));
        // Incompatible checkpoints are held for review; caches are disposable.
        db.update("update legacy_runtime set state='REVIEW' where kind='checkpoint'");
        db.update("delete from legacy_runtime where kind='cache'");
        assertEquals("REVIEW",db.queryForObject("select state from legacy_runtime where kind='checkpoint'",String.class));
        assertEquals(0,count(db,"select count(*) from legacy_runtime where kind='cache'"));
        var mapped=db.query("select m.school,m.member_id,l.id,l.content_text from legacy_memory l join legacy_map m on m.legacy_id=l.legacy_id order by l.id",
            (r,n)->new CareImport.MemoryRow(r.getString(1),r.getString(2),r.getLong(3),r.getString(4),1));
        assertEquals(2,mapped.size());
        String run="0123456789abcdef0123456789abcdef";
        var a=manifest("batch-a",List.of(new CareImport.SessionRow("school-a","member-a","session-a",null,null,"summary",false,1)),
            List.of(new CareImport.TurnRow("school-a","member-a","session-a",run,"synthetic","local",false,"RUNNING",null,List.of(),null,1)),
            List.of(mapped.getFirst()),List.of(new CareImport.RiskRow("school-a","member-a",run,"event-a","rule","REVIEW",1)));
        String hash=CareStore.hash("batch-a");
        assertThrows(IllegalStateException.class,()->fenced(tx,db,"school-a","java",()->importer.apply(a,hash,true)));
        db.update("update rehearsal_fence set owner_name='frozen' where school='school-a'");
        assertThrows(org.springframework.transaction.UnexpectedRollbackException.class,()->fenced(tx,db,"school-a","frozen",()->importer.apply(a,hash,false)));
        assertEquals(0,count(db,"select count(*) from care_memory"));
        fenced(tx,db,"school-a","frozen",()->importer.apply(a,hash,true));
        fenced(tx,db,"school-a","frozen",()->importer.apply(a,hash,true));
        assertEquals("RETRY",db.queryForObject("select state from care_turn",String.class));
        assertEquals("REVIEW",db.queryForObject("select state from care_outbox",String.class));
        var b=manifest("batch-b",List.of(),List.of(),List.of(mapped.get(1)),List.of());
        db.update("update rehearsal_fence set owner_name='frozen' where school='school-b'");
        fenced(tx,db,"school-b","frozen",()->importer.apply(b,CareStore.hash("batch-b"),true));
        db.update("update rehearsal_fence set owner_name='java' where school='school-a'");
        assertThrows(IllegalStateException.class,()->fenced(tx,db,"school-a","legacy",()->fail("stale writer")));
        db.update("insert into legacy_memory values (4,'old-a','increment')");
        var deltaRows=db.query("select m.school,m.member_id,l.id,l.content_text from legacy_memory l join legacy_map m on m.legacy_id=l.legacy_id where l.id>3",
            (r,n)->new CareImport.MemoryRow(r.getString(1),r.getString(2),r.getLong(3),r.getString(4),2));
        var delta=manifest("delta-a",List.of(),List.of(),deltaRows,List.of());
        fenced(tx,db,"school-a","java",()->importer.apply(delta,CareStore.hash("delta-a"),true));
        assertEquals(3,count(db,"select count(*) from care_memory"));
        assertEquals(0,count(db,"select count(*) from legacy_memory l join legacy_map m on m.legacy_id=l.legacy_id left join care_memory c on c.tenant=m.school and c.member_id=m.member_id and c.memory_id=l.id and c.content_text=l.content_text where c.memory_id is null"));
        db.update("delete from identity_grant where grant_id='grant-a'");
        assertEquals(0,count(db,"select count(*) from identity_grant where member_id='member-a'"));
        assertEquals("alpha",db.queryForObject("select content_text from care_memory where tenant='school-a' and memory_id=1",String.class));
        assertEquals(0,count(db,"select count(*) from care_memory where tenant='school-b' and memory_id=1"));
        assertEquals(1,count(db0,"select count(*) from identity_grant where member_id='member-a'"));
        assertEquals("DELIVERED",db.queryForObject("select state from notify_task where id='n1'",String.class));
        assertEquals("UNKNOWN",db.queryForObject("select state from notify_task where id='n2'",String.class));
        assertEquals(1,count(db,"select count(*) from knowledge_version where tenant_id='school-a' and status='BUILDING' and digest=?",CareStore.hash("synthetic content")));
        // Failure after a new write: freeze first. Legacy cannot accept the delta with equivalent isolation.
        db.update("update rehearsal_fence set owner_name='frozen' where school='school-a'");
        assertThrows(IllegalStateException.class,()->fenced(tx,db,"school-a","java",()->fail("frozen writer")));
        assertThrows(IllegalStateException.class,()->fenced(tx,db,"school-a","legacy",()->fail("unsafe rollback")));
        assertEquals(1,count(db,"select count(*) from care_memory where tenant='school-a' and memory_id=4"));
        assertEquals(1,count(db,"select count(*) from notify_task where state='DELIVERED'"));
        assertEquals(1,count(db,"select count(*) from notify_task where state='UNKNOWN'"));
        // Isolated read-only fallback: a dedicated principal can read one school view only.
        db.execute("create view school_a_readonly as select member_id,memory_id,content_text from care_memory where tenant='school-a'");
        db.execute("create user rehearsal_reader password 'synthetic-only'");
        db.execute("grant select on school_a_readonly to rehearsal_reader");
        var reader=new JdbcTemplate(new DriverManagerDataSource(
            "jdbc:h2:file:"+temp.resolve("restored").toAbsolutePath()+";MODE=MySQL;DATABASE_TO_LOWER=TRUE","rehearsal_reader","synthetic-only"));
        assertEquals(2,count(reader,"select count(*) from school_a_readonly"));
        assertThrows(org.springframework.dao.DataAccessException.class,()->reader.update("delete from school_a_readonly"));
        assertThrows(org.springframework.dao.DataAccessException.class,()->reader.queryForObject("select count(*) from care_memory",Integer.class));
        // Original remains unchanged after rehearsal.
        assertEquals(0,count(db0,"select count(*) from care_memory"));
    }
}
