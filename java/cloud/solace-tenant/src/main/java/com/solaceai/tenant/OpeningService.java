package com.solaceai.tenant;

import com.solaceai.tcc.BranchCommand;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.server.ResponseStatusException;

@Service
public class OpeningService {
    private final JdbcTemplate db;
    private final BranchRouter router;
    private final GlobalOpening global;
    private final SeataStatusReader seata;
    private final TransactionTemplate tx;
    public OpeningService(JdbcTemplate db, BranchRouter router, GlobalOpening global, SeataStatusReader seata) {
        this.db=db; this.router=router; this.global=global; this.seata=seata;
        tx=new TransactionTemplate(new DataSourceTransactionManager(db.getDataSource()));
    }
    private record Row(OpeningRequest request, String xid, String state) {}
    private Row row(String id) {
        var rows=db.query("select tenant_id,account_id,school_code,school_name,xid,state from opening where opening_id=?",
                (rs,n)->new Row(new OpeningRequest(id,rs.getString(1),rs.getString(2),rs.getString(3),rs.getString(4)),rs.getString(5),rs.getString(6)),id);
        return rows.isEmpty()?null:rows.getFirst();
    }
    public String open(OpeningRequest request) {
        request.validate();
        Row existing=row(request.openingId());
        if (existing != null) {
            if (!existing.request.equals(request)) throw new ResponseStatusException(HttpStatus.CONFLICT);
            if (existing.xid != null) return reconcile(request.openingId());
            return start(request);
        }
        if (!router.accountExists(request.accountId())) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Account unavailable");
        try {
            db.update("insert into opening(opening_id,tenant_id,account_id,school_code,school_name,state) values(?,?,?,?,?,'CREATED')",
                    request.openingId(),request.tenantId(),request.accountId(),request.schoolCode(),request.schoolName());
        } catch (DuplicateKeyException e) {
            Row r=row(request.openingId());
            if (r == null || !r.request.equals(request)) throw new ResponseStatusException(HttpStatus.CONFLICT);
            return r.state;
        }
        return start(request);
    }
    private String start(OpeningRequest request) {
        String token=java.util.UUID.randomUUID().toString();
        long now=System.currentTimeMillis();
        int claimed=db.update("update opening set state='STARTING',attempt_token=?,lease_until=? where opening_id=? and xid is null and (state='CREATED' or (state='STARTING' and lease_until<?))",
                token,now+90000,request.openingId(),now);
        if (claimed != 1) return row(request.openingId()).state;
        try { global.execute(request,token); }
        catch (RuntimeException e) {
            db.update("update opening set state='CREATED' where opening_id=? and attempt_token=? and xid is null",request.openingId(),token);
            db.update("update opening set state='ABORT_REQUESTED' where opening_id=? and attempt_token=? and state='RUNNING'",request.openingId(),token);
        }
        return reconcile(request.openingId());
    }
    public String recover(String openingId) {
        Row r=row(openingId);
        if (r == null) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        if (r.xid == null && (r.state.equals("CREATED") || r.state.equals("STARTING"))) return start(r.request);
        return reconcile(openingId);
    }
    /** Only a confirmed branch proves that the global commit decision has been made. */
    public String reconcile(String openingId) {
        Row r=row(openingId);
        if (r == null) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        if (r.state.equals("READY") || r.state.equals("CANCELLED")) return r.state;
        if (r.xid == null) return r.state;
        db.update("update opening set state='ABORT_REQUESTED' where opening_id=? and state='RUNNING' and lease_until<?",
                openingId,System.currentTimeMillis());
        r=row(openingId);
        if (r.state.equals("RUNNING") || r.state.equals("PREPARED")) {
            try {
                var status=seata.status(r.xid);
                if (status == org.apache.seata.core.model.GlobalStatus.Rollbacking
                        || status == org.apache.seata.core.model.GlobalStatus.RollbackRetrying
                        || status == org.apache.seata.core.model.GlobalStatus.Rollbacked
                        || status == org.apache.seata.core.model.GlobalStatus.TimeoutRollbacking
                        || status == org.apache.seata.core.model.GlobalStatus.TimeoutRollbacked)
                    db.update("update opening set state='ABORT_REQUESTED' where opening_id=? and state in ('RUNNING','PREPARED')",openingId);
            } catch (Exception ignored) { /* TC unavailable. Preserve the decision for a later reconciliation. */ }
        }
        r=row(openingId);
        var branches=db.query("select branch_name,xid,branch_id from opening_branch where opening_id=?",
                (rs,n)->new Branch(rs.getString(1),rs.getString(2),rs.getLong(3)),openingId);
        if (r.state.equals("ABORT_REQUESTED")) {
            try {
                for (Branch b:branches) {
                    String state=(String)router.invoke("status",r.request.command(b.name),b.xid,b.id);
                    if (state.equals("CONFIRMED") || state.equals("CONFLICT")) {
                        db.update("update opening set state='REVIEW' where opening_id=?",openingId);
                        return "REVIEW";
                    }
                    if (!Boolean.TRUE.equals(router.invoke("cancel",r.request.command(b.name),b.xid,b.id))) return "PENDING";
                }
                db.update("update opening set state='CANCELLED' where opening_id=?",openingId);
                return "CANCELLED";
            } catch (RuntimeException e) { return "PENDING"; }
        }
        if (!branches.isEmpty() && branches.size()!=3) {
            try {
                boolean cancelled=true;
                for (Branch b:branches) cancelled &= "CANCELLED".equals(router.invoke("status",r.request.command(b.name),b.xid,b.id));
                if (cancelled) {
                    db.update("update opening set state='CANCELLED' where opening_id=?",openingId);
                    return "CANCELLED";
                }
            } catch (RuntimeException ignored) { }
            return "PENDING";
        }
        if (branches.isEmpty()) return "PENDING";
        var states=new java.util.HashMap<String,String>();
        try {
            for (Branch b:branches) {
                if (!r.xid.equals(b.xid)) return "REVIEW";
                states.put(b.name,(String)router.invoke("status",r.request.command(b.name),b.xid,b.id));
            }
            if (states.values().stream().allMatch("CANCELLED"::equals)) {
                db.update("update opening set state='CANCELLED' where opening_id=?",openingId);
                return "CANCELLED";
            }
            boolean committed=states.containsValue("CONFIRMED");
            if (committed && states.values().stream().allMatch(s->s.equals("CONFIRMED") || s.equals("TRIED"))) {
                for (Branch b:branches) if (states.get(b.name).equals("TRIED"))
                    router.invoke("confirm",r.request.command(b.name),b.xid,b.id);
                for (Branch b:branches) if (!"CONFIRMED".equals(router.invoke("status",r.request.command(b.name),b.xid,b.id))) return "PENDING";
                String tenantId=r.request.tenantId();
                tx.executeWithoutResult(s->{
                    if (db.update("update school set state='READY' where tenant_id=? and opening_id=? and state in ('PREPARED','READY')",tenantId,openingId) != 1)
                        throw new IllegalStateException("School reservation unavailable");
                    if (db.update("update opening set state='READY' where opening_id=? and state in ('PREPARED','READY')",openingId) != 1)
                        throw new IllegalStateException("Opening decision unavailable");
                });
                return "READY";
            }
            if (committed && states.values().stream().anyMatch(s->!s.equals("CONFIRMED") && !s.equals("TRIED"))) {
                db.update("update opening set state='REVIEW' where opening_id=?",openingId);
                return "REVIEW";
            }
        } catch (RuntimeException e) { return "PENDING"; }
        return "PENDING";
    }
    private record Branch(String name,String xid,long id) {}
    public boolean ready(String tenantId) {
        Integer count=db.queryForObject("select count(*) from school s join opening o on s.opening_id=o.opening_id where s.tenant_id=? and s.state='READY' and o.state='READY'",Integer.class,tenantId);
        return count != null && count == 1;
    }
}
