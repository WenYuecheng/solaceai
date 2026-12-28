package com.solaceai.tenant;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

@Component
public class OpeningRecovery {
    private final JdbcTemplate db;
    private final OpeningService service;
    private String cursor="";
    public OpeningRecovery(JdbcTemplate db,OpeningService service) { this.db=db; this.service=service; }
    @Scheduled(fixedDelayString="${solace.opening.recovery-delay-ms:15000}",initialDelayString="${solace.opening.recovery-delay-ms:15000}")
    public synchronized void recover() {
        var ids=db.queryForList("select opening_id from opening where state in ('CREATED','STARTING','RUNNING','PREPARED','ABORT_REQUESTED') and opening_id>? order by opening_id limit 100",String.class,cursor);
        for (String id:ids) {
            try { service.recover(id); }
            catch (RuntimeException ignored) { /* A later pass retries unavailable dependencies. */ }
        }
        cursor=ids.size()<100 ? "" : ids.getLast();
    }
}
