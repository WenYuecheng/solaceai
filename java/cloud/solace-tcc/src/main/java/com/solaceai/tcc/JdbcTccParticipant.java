package com.solaceai.tcc;

import java.util.Objects;
import org.apache.seata.core.context.RootContext;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

/** Each service owns its fence and business rows in the same local transaction. */
public abstract class JdbcTccParticipant implements TccParticipant {
    protected final JdbcTemplate db;
    private final String branchName;
    private final TransactionTemplate tx;
    protected JdbcTccParticipant(JdbcTemplate db, String branchName) {
        this.db = db;
        this.branchName = branchName;
        this.tx = new TransactionTemplate(new DataSourceTransactionManager(Objects.requireNonNull(db.getDataSource())));
    }
    protected abstract void reserve(BranchCommand c);
    protected abstract void confirmReservation(BranchCommand c);
    protected abstract void cancelReservation(BranchCommand c);
    private record Fence(String xid, long branchId, String tenant, String account, String code, String name, String state) {}
    private Fence find(BranchCommand c, boolean lock) {
        var rows = db.query("select xid,branch_id,tenant_id,account_id,school_code,school_name,state from tcc_branch where opening_id=? and branch_name=?" + (lock ? " for update" : ""),
                (rs, n) -> new Fence(rs.getString(1), rs.getLong(2), rs.getString(3), rs.getString(4), rs.getString(5), rs.getString(6), rs.getString(7)), c.openingId(), branchName);
        return rows.isEmpty() ? null : rows.getFirst();
    }
    private boolean matches(Fence f, BranchCommand c) {
        return f.xid.equals(RootContext.getXID()) && f.branchId == BranchScope.id()
                && Objects.equals(f.tenant, c.tenantId()) && Objects.equals(f.account, c.accountId())
                && Objects.equals(f.code, c.schoolCode()) && Objects.equals(f.name, c.schoolName());
    }
    private void validate(BranchCommand c) {
        if (RootContext.getXID() == null) throw new IllegalStateException("Missing XID");
        BranchScope.id();
        if (c == null || !branchName.equals(c.branch()) || c.openingId() == null || c.openingId().isBlank()
                || c.tenantId() == null || c.tenantId().isBlank() || c.accountId() == null || c.accountId().isBlank())
            throw new IllegalArgumentException("Invalid branch command");
    }
    private void insert(BranchCommand c, String state) {
        db.update("insert into tcc_branch(opening_id,branch_name,xid,branch_id,tenant_id,account_id,school_code,school_name,state) values(?,?,?,?,?,?,?,?,?)",
                c.openingId(), branchName, RootContext.getXID(), BranchScope.id(), c.tenantId(), c.accountId(), c.schoolCode(), c.schoolName(), state);
    }
    private void state(BranchCommand c, String state) {
        db.update("update tcc_branch set state=? where opening_id=? and branch_name=?", state, c.openingId(), branchName);
    }
    private boolean execute(BranchCommand c, String operation) {
        validate(c);
        for (int attempt = 0; ; attempt++) {
            try {
                return Boolean.TRUE.equals(tx.execute(s -> {
                    Fence f = find(c, true);
                    if (f != null && !matches(f, c)) return false;
                    if (operation.equals("try")) {
                        if (f != null) return f.state.equals("TRIED") || f.state.equals("CONFIRMED");
                        insert(c, "TRIED");
                        reserve(c);
                        return true;
                    }
                    if (operation.equals("cancel")) {
                        if (f == null) { insert(c, "CANCELLED"); return true; }
                        if (f.state.equals("CANCELLED")) return true;
                        if (!f.state.equals("TRIED")) return false;
                        cancelReservation(c);
                        state(c, "CANCELLED");
                        return true;
                    }
                    if (f == null) return false;
                    if (f.state.equals("CONFIRMED")) return true;
                    if (!f.state.equals("TRIED")) return false;
                    confirmReservation(c);
                    state(c, "CONFIRMED");
                    return true;
                }));
            } catch (DuplicateKeyException e) {
                if (attempt >= 2) throw e;
            }
        }
    }
    public final boolean tryPrepare(BranchCommand c) { return execute(c, "try"); }
    public final boolean confirm(BranchCommand c) { return execute(c, "confirm"); }
    public final boolean cancel(BranchCommand c) { return execute(c, "cancel"); }
    public final String status(BranchCommand c) {
        validate(c);
        Fence f = find(c, false);
        return f == null ? "ABSENT" : matches(f, c) ? f.state : "CONFLICT";
    }
}
