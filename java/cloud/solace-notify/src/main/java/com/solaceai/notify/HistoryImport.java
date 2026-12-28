package com.solaceai.notify;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnExpression;
import org.springframework.context.annotation.Profile;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

/** Import while both legacy and new senders are frozen. Never overwrite existing outcomes. */
@RestController
@Profile({"p3","test"})
@ConditionalOnExpression("\"${solace.p3-enabled:false}\" == \"true\" and \"${solace.p4-enabled:false}\" == \"true\" and '${solace.notify.owner}' == 'migration'")
public class HistoryImport {
    private final NotifyStore store;
    private final String secret;
    public HistoryImport(NotifyStore store,@Value("${solace.internal-secret}") String secret) { this.store=store;this.secret=secret; }
    public record Row(String tenant,String eventId,String recipient,String state) {}
    @PostMapping("/internal/notify/history")
    public java.util.Map<String,Boolean> importRow(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@RequestBody Row row) {
        if(!InternalAccess.authorized(secret,supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        if(!Contracts.id(row.tenant())||!Contracts.id(row.eventId())||!Contracts.id(row.recipient())
            ||!java.util.Set.of("DELIVERED","UNKNOWN","PENDING","LOG_ONLY").contains(row.state()))
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        store.importRow(row);
        return java.util.Map.of("imported",true);
    }
}
