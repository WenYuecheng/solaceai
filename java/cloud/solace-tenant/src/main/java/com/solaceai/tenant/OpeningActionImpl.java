package com.solaceai.tenant;

import com.solaceai.tcc.*;
import org.apache.seata.rm.tcc.api.BusinessActionContext;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;

@Component
public class OpeningActionImpl implements OpeningAction {
    private final BranchRouter router;
    private final JdbcTemplate db;
    private final ObjectMapper json;
    private final TransactionTemplate tx;
    public OpeningActionImpl(BranchRouter router, JdbcTemplate db, ObjectMapper json) {
        this.router=router; this.db=db; this.json=json;
        this.tx=new TransactionTemplate(new DataSourceTransactionManager(db.getDataSource()));
    }
    public record ActionKey(String openingId,String branch) {}
    private BranchCommand decode(String payload, String xid) {
        ActionKey key=json.readValue(payload,ActionKey.class);
        return db.queryForObject("select tenant_id,account_id,school_code,school_name from opening where opening_id=? and xid=?",
                (rs,n)->new BranchCommand(key.openingId(),rs.getString(1),rs.getString(2),key.branch(),rs.getString(3),rs.getString(4)),
                key.openingId(),xid);
    }
    public boolean prepare(BusinessActionContext context, String payload) {
        BranchCommand c=decode(payload,context.getXid());
        try {
            Boolean allowed=tx.execute(s->{
                var states=db.queryForList("select state from opening where opening_id=? and xid=? for update",
                        String.class,c.openingId(),context.getXid());
                if (states.isEmpty() || !states.getFirst().equals("RUNNING")) return false;
                db.update("insert into opening_branch(opening_id,branch_name,xid,branch_id) values(?,?,?,?)",
                        c.openingId(),c.branch(),context.getXid(),context.getBranchId());
                return true;
            });
            if (!Boolean.TRUE.equals(allowed)) return false;
        } catch (DuplicateKeyException e) {
            var keys=db.query("select opening_id,branch_name from opening_branch where xid=? and branch_id=?",
                    (rs,n)->new ActionKey(rs.getString(1),rs.getString(2)),context.getXid(),context.getBranchId());
            if (keys.isEmpty() || !keys.getFirst().equals(new ActionKey(c.openingId(),c.branch()))) return false;
        }
        return Boolean.TRUE.equals(router.invoke("try",c,context.getXid(),context.getBranchId()));
    }
    private boolean finish(BusinessActionContext context, String operation) {
        var keys=db.query("select opening_id,branch_name from opening_branch where xid=? and branch_id=?",
                (rs,n)->new ActionKey(rs.getString(1),rs.getString(2)),context.getXid(),context.getBranchId());
        if (keys.isEmpty()) {
            if (!operation.equals("cancel")) return false;
            try {
                db.update("insert into opening_branch(opening_id,branch_name,xid,branch_id) values(null,null,?,?)",
                        context.getXid(),context.getBranchId());
                return true;
            } catch (DuplicateKeyException e) {
                return finish(context,operation);
            }
        }
        ActionKey key=keys.getFirst();
        if (key.openingId()==null) return operation.equals("cancel");
        BranchCommand c=decode(json.writeValueAsString(key),context.getXid());
        return Boolean.TRUE.equals(router.invoke(operation,c,context.getXid(),context.getBranchId()));
    }
    public boolean commit(BusinessActionContext context) { return finish(context,"confirm"); }
    public boolean rollback(BusinessActionContext context) { return finish(context,"cancel"); }
}
