package com.solaceai.tcc;

import org.apache.seata.core.context.RootContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;

import static org.junit.jupiter.api.Assertions.*;

class ParticipantTest {
    BranchScope scope;
    JdbcTemplate db;
    JdbcTccParticipant branch;
    BranchCommand cmd = new BranchCommand("opening", "school", "account", "identity");

    @BeforeEach void setup() {
        var ds = new DriverManagerDataSource("jdbc:h2:mem:" + java.util.UUID.randomUUID() + ";MODE=MySQL;DB_CLOSE_DELAY=-1", "sa", "");
        new ResourceDatabasePopulator(new ClassPathResource("tcc/schema.sql")).execute(ds);
        db = new JdbcTemplate(ds);
        db.execute("create table business (id varchar(100) primary key, state varchar(20))");
        branch = new JdbcTccParticipant(db, "identity") {
            protected void reserve(BranchCommand c) { db.update("insert into business values (?, 'TRY')", c.openingId()); }
            protected void confirmReservation(BranchCommand c) { db.update("update business set state='READY' where id=?", c.openingId()); }
            protected void cancelReservation(BranchCommand c) { db.update("delete from business where id=?", c.openingId()); }
        };
        scope = new BranchScope("xid-1", 1);
    }
    @AfterEach void clear() { scope.close(); }
    @Test void confirmAndCancelAreIdempotent() {
        assertTrue(branch.tryPrepare(cmd));
        assertTrue(branch.tryPrepare(cmd));
        assertTrue(branch.confirm(cmd));
        assertTrue(branch.confirm(cmd));
        assertFalse(branch.cancel(cmd));
        assertEquals("READY", db.queryForObject("select state from business", String.class));
    }
    @Test void emptyRollbackPreventsLateTry() {
        assertTrue(branch.cancel(cmd));
        assertTrue(branch.cancel(cmd));
        assertFalse(branch.tryPrepare(cmd));
        assertEquals(0, db.queryForObject("select count(*) from business", Integer.class));
    }
    @Test void rollbackAndConflictingPayload() {
        assertTrue(branch.tryPrepare(cmd));
        assertFalse(branch.tryPrepare(new BranchCommand("opening", "school", "other", "identity")));
        assertTrue(branch.cancel(cmd));
        assertTrue(branch.cancel(cmd));
        assertFalse(branch.confirm(cmd));
        assertEquals(0, db.queryForObject("select count(*) from business", Integer.class));
    }
    @Test void noXidRejected() {
        scope.close();
        assertThrows(IllegalStateException.class, () -> branch.tryPrepare(cmd));
    }
}
