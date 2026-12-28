package com.solaceai.tenant;

import com.solaceai.tcc.BranchCommand;
import com.solaceai.tcc.TccInternalController.Result;
import org.springframework.cloud.openfeign.FeignClient;
import org.springframework.web.bind.annotation.*;

public final class RemoteBranches {
    private RemoteBranches() {}
    @FeignClient(name="solace-identity", contextId="identityBranch", url="${solace.identity.url:}")
    public interface Identity {
        @PostMapping("/internal/tcc/{operation}")
        Result invoke(@PathVariable("operation") String operation, @RequestHeader("X-Solace-Internal-Secret") String secret,
                      @RequestHeader("X-Solace-Xid") String xid, @RequestHeader("X-Solace-BranchId") long branchId,
                      @RequestBody BranchCommand command);
        @GetMapping("/internal/accounts/{id}/exists")
        boolean exists(@PathVariable("id") String id, @RequestHeader("X-Solace-Internal-Secret") String secret);
    }
    @FeignClient(name="solace-knowledge", contextId="knowledgeBranch", url="${solace.knowledge.url:}")
    public interface Knowledge {
        @PostMapping("/internal/tcc/{operation}")
        Result invoke(@PathVariable("operation") String operation, @RequestHeader("X-Solace-Internal-Secret") String secret,
                      @RequestHeader("X-Solace-Xid") String xid, @RequestHeader("X-Solace-BranchId") long branchId,
                      @RequestBody BranchCommand command);
    }
}
