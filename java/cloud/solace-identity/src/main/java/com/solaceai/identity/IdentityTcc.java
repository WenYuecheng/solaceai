package com.solaceai.identity;

import com.solaceai.tcc.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;

@Component
public class IdentityTcc extends JdbcTccParticipant {
    public IdentityTcc(JdbcTemplate db) { super(db,"identity"); }
    static String member(BranchCommand c) { return "opening-" + IdentityService.hash(c.openingId()); }
    protected void reserve(BranchCommand c) {
        int active=db.queryForObject("select count(*) from identity_account where account_id=? and state='ACTIVE'",Integer.class,c.accountId());
        if (active!=1) throw new IllegalStateException("Account unavailable");
        db.update("insert into identity_member(member_id,tenant_id,account_id,number,state,opening_id) values(?,?,?,?,?,?)",
            member(c),c.tenantId(),c.accountId(),"opening:"+c.openingId(),"PENDING",c.openingId());
    }
    protected void confirmReservation(BranchCommand c) {
        if(db.update("update identity_member set state='ACTIVE' where opening_id=? and state='PENDING'",c.openingId())!=1)
            throw new IllegalStateException("Reservation unavailable");
        db.update("insert into identity_grant(grant_id,member_id,role_name) values(?,?,?)",
            IdentityService.id(),member(c),"SCHOOL_ADMIN");
    }
    protected void cancelReservation(BranchCommand c) {
        db.update("delete from identity_member where opening_id=? and state='PENDING'",c.openingId());
    }
}
