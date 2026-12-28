package com.solaceai.tcc;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/internal/tcc")
public class TccInternalController {
    public static final String SECRET_HEADER = InternalAccess.SECRET_HEADER;
    public static final String XID_HEADER = InternalAccess.XID_HEADER;
    private final TccParticipant participant;
    private final String secret;
    public TccInternalController(TccParticipant participant, @Value("${SOLACE_INTERNAL_SECRET:}") String secret) {
        this.participant = participant;
        this.secret = secret;
    }
    public record Result(boolean accepted,String state) {}
    @PostMapping("/{operation}")
    public Object invoke(@PathVariable String operation,
                         @RequestHeader(name = SECRET_HEADER, required = false) String supplied,
                         @RequestHeader(name = XID_HEADER, required = false) String xid,
                         @RequestHeader(name = InternalAccess.BRANCH_HEADER, required = false) String branch,
                         @RequestBody BranchCommand command) {
        if (!InternalAccess.authorized(secret, supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        long branchId;
        try {
            if (xid == null || xid.isBlank() || branch == null) throw new IllegalArgumentException();
            branchId = Long.parseLong(branch);
            if (branchId <= 0) throw new IllegalArgumentException();
        } catch (IllegalArgumentException e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Missing transaction context"); }
        try (var ignored = new BranchScope(xid, branchId)) {
            return switch (operation) {
                case "try" -> new Result(participant.tryPrepare(command),null);
                case "confirm" -> new Result(participant.confirm(command),null);
                case "cancel" -> new Result(participant.cancel(command),null);
                case "status" -> new Result(true,participant.status(command));
                default -> throw new ResponseStatusException(HttpStatus.NOT_FOUND);
            };
        }
    }
}
