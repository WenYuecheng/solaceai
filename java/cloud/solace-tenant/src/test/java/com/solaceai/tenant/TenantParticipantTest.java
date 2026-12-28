package com.solaceai.tenant;

import com.solaceai.tcc.*;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import static org.junit.jupiter.api.Assertions.*;

class TenantParticipantTest {
    @Test void preparedSchoolCannotLoginUntilActivation() {
        var ds = new DriverManagerDataSource("jdbc:h2:mem:tenanttest;MODE=MySQL;DB_CLOSE_DELAY=-1","sa","");
        new ResourceDatabasePopulator(new ClassPathResource("tcc/schema.sql"),new ClassPathResource("db/migration/V1__tenant.sql")).execute(ds);
        var db = new JdbcTemplate(ds);
        var branch = new TenantParticipant(db);
        var c = new BranchCommand("op","school","acct","tenant","code","School");
        try (var scope = new BranchScope("xid", 1)) {
            assertTrue(branch.tryPrepare(c));
            assertTrue(branch.confirm(c));
            assertTrue(branch.confirm(c));
            assertEquals("PREPARED", db.queryForObject("select state from school where tenant_id='school'",String.class));
            assertEquals("CONFIRMED", branch.status(c));
        }
    }
}
