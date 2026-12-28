package com.solaceai.care;

import com.solaceai.tcc.InternalAccess;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.web.bind.annotation.*;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;

/** P4 publisher contract. Acknowledgement means broker confirmation, never recipient delivery. */
@RestController
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareOutbox {
    private final JdbcTemplate db;
    private final TransactionTemplate tx;
    private final String secret;
    public CareOutbox(JdbcTemplate db,PlatformTransactionManager manager,@Value("${solace.internal-secret}") String secret) {
        this.db=db;this.tx=new TransactionTemplate(manager);this.secret=secret;
    }
    private void check(String supplied) {
        if(!InternalAccess.authorized(secret,supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
    }
    public record Receipt(String eventId,String owner,long version) {}
    @PostMapping("/internal/care/outbox/claim")
    public Map<String,Object> claim(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied) {
        check(supplied);
        return tx.execute(st->{
            long now=System.currentTimeMillis();
            var rows=db.queryForList("select * from care_outbox where state='PENDING' or (state='PUBLISHING' and lease_until<=?) order by created_at limit 1 for update",now);
            if(rows.isEmpty()) return Map.of("available",false);
            var r=rows.getFirst();String event=(String)r.get("event_id"),owner=CareStore.id();
            long version=((Number)r.get("lease_version")).longValue()+1;
            db.update("update care_outbox set state='PUBLISHING',lease_owner=?,lease_until=?,lease_version=? where event_id=?",
                owner,now+30000,version,event);
            return Map.of("available",true,"event",Map.of("tenant",r.get("tenant"),"eventId",event,"type",r.get("event_type"),
                "version",r.get("schema_version")),"receipt",new Receipt(event,owner,version));
        });
    }
    @PostMapping("/internal/care/outbox/confirm")
    public Map<String,Boolean> confirm(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@RequestBody Receipt receipt) {
        check(supplied);
        int changed=db.update("update care_outbox set state='PUBLISHED',lease_owner=null,lease_until=0 where event_id=? and state='PUBLISHING' and lease_owner=? and lease_version=? and lease_until>?",
            receipt.eventId(),receipt.owner(),receipt.version(),System.currentTimeMillis());
        if(changed!=1) throw new ResponseStatusException(HttpStatus.CONFLICT,"Outbox lease expired");
        return Map.of("confirmed",true);
    }
}
