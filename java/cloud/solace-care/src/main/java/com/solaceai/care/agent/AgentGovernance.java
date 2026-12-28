package com.solaceai.care.agent;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.dao.DuplicateKeyException;
import java.time.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;

/** Shared, transactional credit reservations and circuit state. Credits are configured units, not billed currency. */
@Component
public class AgentGovernance {
    private final JdbcTemplate db;
    private final TransactionTemplate tx;
    private final long accountLimit, totalLimit, lifetimeLimit;
    public AgentGovernance(JdbcTemplate db, PlatformTransactionManager manager,
            @Value("${solace.agent.account-daily-credits:200000}") long accountLimit,
            @Value("${solace.agent.total-daily-credits:2000000}") long totalLimit,
            @Value("${solace.agent.lifetime-credits:200000000}") long lifetimeLimit) {
        if (accountLimit<1 || totalLimit<1 || lifetimeLimit<1) throw new IllegalArgumentException("Invalid quota");
        this.db=db; this.tx=new TransactionTemplate(manager); this.accountLimit=accountLimit; this.totalLimit=totalLimit;
        this.lifetimeLimit=lifetimeLimit;
        db.execute("CREATE TABLE IF NOT EXISTS agent_credit (bucket VARCHAR(150) PRIMARY KEY, used_units BIGINT NOT NULL)");
        db.execute("CREATE TABLE IF NOT EXISTS agent_circuit (bucket VARCHAR(150) PRIMARY KEY, failures INTEGER NOT NULL, open_until BIGINT NOT NULL)");
        db.execute("CREATE TABLE IF NOT EXISTS agent_reservation (id VARCHAR(36) PRIMARY KEY, all_bucket VARCHAR(150) NOT NULL, account_bucket VARCHAR(150) NOT NULL, amount BIGINT NOT NULL, settled INTEGER NOT NULL)");
    }
    static String key(String text) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8))); }
        catch (Exception e) { throw new IllegalStateException(e); }
    }
    private void creditRow(String bucket) {
        try { db.update("INSERT INTO agent_credit(bucket,used_units) VALUES (?,0)",bucket); }
        catch (DuplicateKeyException ignored) { }
    }
    public Reservation reserve(String tenant,String member,long amount) {
        if (amount<1 || amount>Math.min(lifetimeLimit,Math.min(accountLimit,totalLimit))) throw new IllegalStateException("Credit limit");
        String day=LocalDate.now(ZoneOffset.UTC).toString();
        String all="all:"+day, account="account:"+day+":"+key(tenant+"\0"+member);
        String id=java.util.UUID.randomUUID().toString();
        tx.executeWithoutResult(s->{
            // Always lock the global bucket first to avoid inconsistent lock ordering.
            creditRow("all:lifetime"); creditRow(all); creditRow(account);
            if (db.update("UPDATE agent_credit SET used_units=used_units+? WHERE bucket=? AND used_units<=?",amount,"all:lifetime",lifetimeLimit-amount)!=1
                    || db.update("UPDATE agent_credit SET used_units=used_units+? WHERE bucket=? AND used_units<=?",amount,all,totalLimit-amount)!=1
                    || db.update("UPDATE agent_credit SET used_units=used_units+? WHERE bucket=? AND used_units<=?",amount,account,accountLimit-amount)!=1)
                throw new IllegalStateException("Credit limit");
            db.update("INSERT INTO agent_reservation(id,all_bucket,account_bucket,amount,settled) VALUES (?,?,?,?,0)",id,all,account,amount);
        });
        return new Reservation(id,amount);
    }
    public record Reservation(String id,long amount) {}
    public void settle(Reservation r,long actual) {
        if (actual<0 || actual>r.amount()) throw new IllegalArgumentException("Invalid settlement");
        tx.executeWithoutResult(s->{
            var rows=db.queryForList("SELECT all_bucket,account_bucket,amount,settled FROM agent_reservation WHERE id=? FOR UPDATE",r.id());
            if (rows.size()!=1 || ((Number)rows.get(0).get("amount")).longValue()!=r.amount()
                    || ((Number)rows.get(0).get("settled")).intValue()!=0) throw new IllegalStateException("Reservation already settled or invalid");
            var row=rows.get(0); long refund=r.amount()-actual;
            db.update("UPDATE agent_credit SET used_units=used_units-? WHERE bucket=?",refund,"all:lifetime");
            db.update("UPDATE agent_credit SET used_units=used_units-? WHERE bucket=?",refund,row.get("all_bucket"));
            db.update("UPDATE agent_credit SET used_units=used_units-? WHERE bucket=?",refund,row.get("account_bucket"));
            db.update("UPDATE agent_reservation SET settled=1 WHERE id=?",r.id());
        });
    }
    public boolean permit(String service) {
        String k=key(service); long now=System.currentTimeMillis();
        return Boolean.TRUE.equals(tx.execute(s->{
            try { db.update("INSERT INTO agent_circuit(bucket,failures,open_until) VALUES (?,0,0)",k); }
            catch (DuplicateKeyException ignored) { }
            Long until=db.queryForObject("SELECT open_until FROM agent_circuit WHERE bucket=? FOR UPDATE",Long.class,k);
            if (until==null || until==0) return true;
            if (until>now) return false;
            db.update("UPDATE agent_circuit SET open_until=? WHERE bucket=?",now+30000,k);
            return true;
        }));
    }
    public void outcome(String service,boolean success) {
        String k=key(service);
        if (success) db.update("UPDATE agent_circuit SET failures=0,open_until=0 WHERE bucket=?",k);
        else tx.executeWithoutResult(s->{
            db.update("UPDATE agent_circuit SET failures=failures+1 WHERE bucket=?",k);
            db.update("UPDATE agent_circuit SET open_until=? WHERE bucket=? AND failures>=3",System.currentTimeMillis()+30000,k);
        });
    }
}
