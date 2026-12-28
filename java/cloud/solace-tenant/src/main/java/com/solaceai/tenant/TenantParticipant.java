package com.solaceai.tenant;

import com.solaceai.tcc.*;
import org.springframework.jdbc.core.JdbcTemplate;

public final class TenantParticipant extends JdbcTccParticipant {
    public TenantParticipant(JdbcTemplate db) { super(db, "tenant"); }
    protected void reserve(BranchCommand c) {
        if (c.schoolCode() == null || c.schoolCode().isBlank() || c.schoolName() == null || c.schoolName().isBlank())
            throw new IllegalArgumentException("Missing school");
        db.update("insert into school(tenant_id,opening_id,school_code,school_name,state) values(?,?,?,?,'RESERVED')",
                c.tenantId(), c.openingId(), c.schoolCode(), c.schoolName());
    }
    protected void confirmReservation(BranchCommand c) {
        if (db.update("update school set state='PREPARED' where tenant_id=? and opening_id=? and state='RESERVED'",c.tenantId(),c.openingId()) != 1)
            throw new IllegalStateException("Missing school reservation");
    }
    protected void cancelReservation(BranchCommand c) {
        db.update("delete from school where tenant_id=? and opening_id=? and state='RESERVED'",c.tenantId(),c.openingId());
    }
}
