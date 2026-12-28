package com.solaceai.tcc;

import org.apache.seata.core.context.RootContext;

public final class BranchScope implements AutoCloseable {
    private static final ThreadLocal<Long> ID = new ThreadLocal<>();
    private final String previousXid;
    private final Long previousId;
    public BranchScope(String xid, long id) {
        if (xid == null || xid.isBlank() || id < 0) throw new IllegalArgumentException("Missing transaction context");
        previousXid = RootContext.getXID();
        previousId = ID.get();
        if (previousXid != null) RootContext.unbind();
        RootContext.bind(xid);
        ID.set(id);
    }
    static long id() {
        Long id = ID.get();
        if (id == null) throw new IllegalStateException("Missing branch id");
        return id;
    }
    public void close() {
        RootContext.unbind();
        if (previousXid != null) RootContext.bind(previousXid);
        if (previousId == null) ID.remove(); else ID.set(previousId);
    }
}
