package com.solaceai.knowledge;

import com.solaceai.tcc.*;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import static org.junit.jupiter.api.Assertions.*;

class KnowledgeParticipantTest {
    @Test void cancelRemovesOnlyReservedSpace() {
        var ds = new DriverManagerDataSource("jdbc:h2:mem:knowtest;MODE=MySQL;DB_CLOSE_DELAY=-1","sa","");
        new ResourceDatabasePopulator(new ClassPathResource("tcc/schema.sql"),new ClassPathResource("db/migration/V1__knowledge.sql")).execute(ds);
        var db = new JdbcTemplate(ds);
        var branch = new KnowledgeParticipant(db);
        var c = new BranchCommand("op","school","acct","knowledge","code","School");
        try (var scope = new BranchScope("xid", 1)) {
            assertTrue(branch.tryPrepare(c));
            assertTrue(branch.cancel(c));
            assertTrue(branch.cancel(c));
            assertFalse(branch.tryPrepare(c));
            assertEquals(0,db.queryForObject("select count(*) from knowledge_space",Integer.class));
        }
    }
}
