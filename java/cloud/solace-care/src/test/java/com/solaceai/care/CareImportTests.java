package com.solaceai.care;

import org.junit.jupiter.api.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.support.JdbcTransactionManager;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;

class CareImportTests {
    JdbcTemplate db; CareImport importer; CareStore store;
    @BeforeEach void setup() throws Exception {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";MODE=MySQL;DATABASE_TO_LOWER=TRUE;DB_CLOSE_DELAY=-1","sa","");
        db=new JdbcTemplate(ds);new CareMigrations(ds,db).afterPropertiesSet();
        var mapper=JsonMapper.builder().build();
        importer=new CareImport(db,new JdbcTransactionManager(ds),mapper);
        store=new CareStore(db,new JdbcTransactionManager(ds),mapper);
    }
    CareImport.Manifest manifest(Map<String,Integer> counts) {
        return new CareImport.Manifest("batch",counts,
            List.of(new CareImport.SessionRow("school","member","session","campus","dept","summary",false,1)),
            List.of(new CareImport.TurnRow("school","member","session","0123456789abcdef0123456789abcdef","hello","local",false,"RUNNING",null,List.of(),null,1)),
            List.of(new CareImport.MemoryRow("school","member",1,"preference",1)),
            List.of(new CareImport.RiskRow("school","member","0123456789abcdef0123456789abcdef","event","rule","REVIEW",1)),List.of(),List.of(),List.of(),List.of());
    }
    @Test void dryRunCommitReplayAndMismatch() {
        var counts=Map.of("sessions",1,"turns",1,"memories",1,"risks",1,"cases",0,"notes",0,"feedback",0,"audit",0);
        var m=manifest(counts);String hash=CareStore.hash("manifest");
        importer.apply(m,hash,false);
        assertEquals(0,db.queryForObject("select count(*) from care_turn",Integer.class));
        importer.apply(m,hash,true);importer.apply(m,hash,true);
        assertEquals("RETRY",db.queryForObject("select state from care_turn",String.class));
        assertEquals("REVIEW",db.queryForObject("select state from care_outbox",String.class));
        assertEquals(1,db.queryForObject("select count(*) from care_memory",Integer.class));
        var identity=new com.solaceai.api.identity.IdentityContracts.Session("account","school","member",
            List.of(new com.solaceai.api.identity.ResourcePolicy.Grant("STUDENT","campus","dept",null)),List.of("school"));
        var claim=store.begin(identity,"session","0123456789abcdef0123456789abcdef","hello","local",false);
        assertNull(claim.replay());
        assertEquals("RUNNING",db.queryForObject("select state from care_turn",String.class));
        assertThrows(IllegalArgumentException.class,()->importer.apply(m,CareStore.hash("other"),true));
    }
    @Test void mismatchedCountsAndOrphansFailWithoutWrites() {
        assertThrows(IllegalArgumentException.class,()->importer.apply(manifest(Map.of()),CareStore.hash("x"),true));
        var m=manifest(Map.of("sessions",1,"turns",1,"memories",1,"risks",1,"cases",0,"notes",0,"feedback",0,"audit",0));
        var bad=new CareImport.Manifest(m.batchId(),m.counts(),m.sessions(),
            List.of(new CareImport.TurnRow("other","member","session","0123456789abcdef0123456789abcdef","hello","local",false,"DONE","answer",List.of(),null,1)),
            m.memories(),m.risks(),m.cases(),m.notes(),m.feedback(),m.audit());
        assertThrows(IllegalArgumentException.class,()->importer.apply(bad,CareStore.hash("x"),true));
        assertEquals(0,db.queryForObject("select count(*) from care_session",Integer.class));
    }
    @Test void rejectsUnmappablePendingRun() {
        var m=manifest(Map.of("sessions",1,"turns",1,"memories",1,"risks",1,"cases",0,"notes",0,"feedback",0,"audit",0));
        var bad=new CareImport.Manifest(m.batchId(),m.counts(),m.sessions(),List.of(new CareImport.TurnRow("school","member","session","legacy-run","hello","local",false,"RETRY",null,List.of(),null,1)),
            m.memories(),m.risks(),m.cases(),m.notes(),m.feedback(),m.audit());
        assertThrows(IllegalArgumentException.class,()->importer.apply(bad,CareStore.hash("x"),true));
        assertEquals(0,db.queryForObject("select count(*) from care_session",Integer.class));
    }
}
