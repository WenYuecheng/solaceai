package com.solaceai.knowledge;

import com.solaceai.tcc.*;
import org.springframework.jdbc.core.JdbcTemplate;

public final class KnowledgeParticipant extends JdbcTccParticipant {
    public KnowledgeParticipant(JdbcTemplate db) { super(db, "knowledge"); }
    protected void reserve(BranchCommand c) {
        db.update("insert into knowledge_space(tenant_id,opening_id,state) values(?,?,'RESERVED')",c.tenantId(),c.openingId());
    }
    protected void confirmReservation(BranchCommand c) {
        if (db.update("update knowledge_space set state='PREPARED' where tenant_id=? and opening_id=? and state='RESERVED'",c.tenantId(),c.openingId()) != 1)
            throw new IllegalStateException("Missing space reservation");
    }
    protected void cancelReservation(BranchCommand c) {
        db.update("delete from knowledge_space where tenant_id=? and opening_id=? and state='RESERVED'",c.tenantId(),c.openingId());
    }
}
