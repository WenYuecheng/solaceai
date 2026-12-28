package com.solaceai.notify;

import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import org.springframework.core.io.ClassPathResource;
import org.springframework.web.server.ResponseStatusException;
import java.util.UUID;
import static org.junit.jupiter.api.Assertions.*;

class P5HistoryRecoveryTest {
    @Test void importedOutcomesCannotBeReclaimedOrOverwritten() {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+UUID.randomUUID()+";MODE=MySQL;DB_CLOSE_DELAY=-1","sa","");
        new ResourceDatabasePopulator(new ClassPathResource("schema.sql")).execute(ds);
        var db=new JdbcTemplate(ds);
        var store=new NotifyStore(db);
        var delivered=new HistoryImport.Row("school-a","event-1","member-a","DELIVERED");
        var unknown=new HistoryImport.Row("school-a","event-2","member-a","UNKNOWN");
        var pending=new HistoryImport.Row("school-b","event-3","member-b","PENDING");
        store.importRow(delivered);store.importRow(unknown);store.importRow(pending);
        store.importRow(delivered);store.importRow(unknown);
        assertThrows(ResponseStatusException.class,()->store.importRow(new HistoryImport.Row("school-a","event-2","member-a","PENDING")));
        assertEquals(3,db.queryForObject("select count(*) from notify_task",Integer.class));
        assertEquals(1,store.pending().size());
        String sent=db.queryForObject("select id from notify_task where event_id='event-1'",String.class);
        String uncertain=db.queryForObject("select id from notify_task where event_id='event-2'",String.class);
        String ready=db.queryForObject("select id from notify_task where event_id='event-3'",String.class);
        assertNull(store.claim(sent));assertNull(store.claim(uncertain));assertNotNull(store.claim(ready));
        assertThrows(ResponseStatusException.class,()->store.resolve("school-b",uncertain,"reviewer","DELIVERED","ref-1"));
        store.resolve("school-a",uncertain,"reviewer","DELIVERED","ref-1");
        assertNull(store.claim(uncertain));
    }
}
