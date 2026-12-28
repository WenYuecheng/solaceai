package com.solaceai.tenant;

import com.solaceai.tcc.BranchCommand;
import org.apache.seata.core.context.RootContext;
import org.apache.seata.spring.annotation.GlobalTransactional;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import tools.jackson.databind.ObjectMapper;

@Service
public class GlobalOpening {
    private final OpeningAction action;
    private final JdbcTemplate db;
    private final ObjectMapper json;
    public GlobalOpening(OpeningAction action, JdbcTemplate db, ObjectMapper json) {
        this.action=action; this.db=db; this.json=json;
    }
    @GlobalTransactional(name="solace-school-opening", rollbackFor=Exception.class, timeoutMills=60000)
    public void execute(OpeningRequest request,String token) {
        String xid=RootContext.getXID();
        if (xid == null) throw new IllegalStateException("Seata global transaction not started");
        if (db.update("update opening set xid=?,state='RUNNING' where opening_id=? and attempt_token=? and state='STARTING' and xid is null",
                xid,request.openingId(),token) != 1) throw new IllegalStateException("Opening claim expired");
        for (String branch : new String[]{"tenant","identity","knowledge"}) {
            if (!action.prepare(null,json.writeValueAsString(new OpeningActionImpl.ActionKey(request.openingId(),branch))))
                throw new IllegalStateException("Branch preparation rejected");
        }
        if (db.update("update opening set state='PREPARED' where opening_id=? and xid=? and state='RUNNING'",request.openingId(),xid) != 1)
            throw new IllegalStateException("Opening no longer active");
    }
}
