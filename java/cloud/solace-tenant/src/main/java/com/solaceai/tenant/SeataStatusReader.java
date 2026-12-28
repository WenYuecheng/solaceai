package com.solaceai.tenant;

import org.apache.seata.core.exception.TransactionException;
import org.apache.seata.core.model.GlobalStatus;
import org.apache.seata.tm.api.GlobalTransactionContext;
import org.springframework.stereotype.Component;

@Component
public class SeataStatusReader {
    public GlobalStatus status(String xid) throws TransactionException {
        return GlobalTransactionContext.reload(xid).getStatus();
    }
}
