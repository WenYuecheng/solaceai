package com.solaceai.tenant;

import com.solaceai.tcc.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

@Component
public class BranchRouter {
    private final TenantParticipant tenant;
    private final RemoteBranches.Identity identity;
    private final RemoteBranches.Knowledge knowledge;
    private final String secret;
    public BranchRouter(TenantParticipant tenant, RemoteBranches.Identity identity, RemoteBranches.Knowledge knowledge,
                        @Value("${SOLACE_INTERNAL_SECRET:}") String secret) {
        this.tenant=tenant; this.identity=identity; this.knowledge=knowledge; this.secret=secret;
    }
    public boolean accountExists(String id) { return !secret.isBlank() && identity.exists(id,secret); }
    public Object invoke(String operation, BranchCommand c, String xid, long branchId) {
        if (secret.isBlank()) throw new IllegalStateException("Internal secret not configured");
        if (c.branch().equals("identity") || c.branch().equals("knowledge")) {
            var result = c.branch().equals("identity") ? identity.invoke(operation,secret,xid,branchId,c)
                    : knowledge.invoke(operation,secret,xid,branchId,c);
            return operation.equals("status") ? result.state() : result.accepted();
        }
        if (!c.branch().equals("tenant")) throw new IllegalArgumentException("Unknown branch");
        try (var scope = new BranchScope(xid,branchId)) {
            return switch(operation) {
                case "try" -> tenant.tryPrepare(c);
                case "confirm" -> tenant.confirm(c);
                case "cancel" -> tenant.cancel(c);
                case "status" -> tenant.status(c);
                default -> throw new IllegalArgumentException("Unknown operation");
            };
        }
    }
}
