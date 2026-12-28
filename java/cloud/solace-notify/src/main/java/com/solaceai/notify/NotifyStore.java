package com.solaceai.notify;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import java.util.*;
import com.solaceai.notify.Contracts.*;

@Service
public class NotifyStore {
    private final JdbcTemplate db;
    public NotifyStore(JdbcTemplate db) { this.db=db; }
    private static String id() { return UUID.randomUUID().toString(); }
    private static long now() { return System.currentTimeMillis(); }
    @Transactional
    public void accept(Event e,Risk risk) {
        if(!e.valid()||!e.tenant().equals(risk.tenant())||!e.eventId().equals(risk.eventId()))
            throw new IllegalArgumentException("Scope rejected");
        try { db.update("insert into notify_event(tenant,event_id) values(?,?)",e.tenant(),e.eventId()); }
        catch(DuplicateKeyException duplicate) { return; }
        reconcileDuty(e,risk);
    }
    public void reconcileDuty(Event e,Risk risk) {
        if(!e.valid()||!e.tenant().equals(risk.tenant())||!e.eventId().equals(risk.eventId()))
            throw new IllegalArgumentException("Scope rejected");
        for(String recipient:new HashSet<>(risk.recipients())) {
            if(!Contracts.id(recipient)) throw new IllegalArgumentException("Recipient rejected");
            String taskId=id();
            try { db.update("insert into notify_task(id,tenant,event_id,recipient,state,attempts,lease_until,updated_at) values(?,?,?,?,'PENDING',0,0,?)",
                taskId,e.tenant(),e.eventId(),recipient,now());
                audit(e.tenant(),taskId,"system","ACCEPT",null); }
            catch(DuplicateKeyException ignored) {}
        }
    }
    public List<Map<String,Object>> tasks(String tenant,boolean dead) {
        String sql="select id,event_id,recipient,state,attempts,updated_at from notify_task where tenant=?"
            +(dead?" and state in ('UNKNOWN','DEAD')":"")+" order by updated_at desc";
        return db.query(sql,(rs,n)->{
            var m=new LinkedHashMap<String,Object>();
            m.put("id",rs.getString("id"));m.put("eventId",rs.getString("event_id"));
            m.put("recipient",rs.getString("recipient"));m.put("state",rs.getString("state"));
            m.put("attempts",rs.getInt("attempts"));m.put("updatedAt",rs.getLong("updated_at"));return m;
        },tenant);
    }
    public List<Map<String,Object>> pending() {
        return db.queryForList("select id,tenant,event_id,recipient,attempts from notify_task where state='PENDING' order by updated_at limit 50");
    }
    @Transactional
    public void expire() {
        var rows=db.query("select id,tenant from notify_task where state='SENDING' and lease_until<=?",(rs,n)->Map.of("id",rs.getString(1),"tenant",rs.getString(2)),now());
        for(var r:rows) if(db.update("update notify_task set state='UNKNOWN',lease_owner=null,updated_at=? where id=? and state='SENDING' and lease_until<=?",now(),r.get("id"),now())==1)
            audit(r.get("tenant"),r.get("id"),"system","UNKNOWN_EXPIRED",null);
    }
    private void audit(String tenant,String task,String actor,String action,String reference) {
        db.update("insert into notify_audit(id,tenant,task_id,actor,action,at_time,evidence_ref) values(?,?,?,?,?,?,?)",
            id(),tenant,task,actor,action,now(),reference);
    }
    @Transactional
    public String claim(String id) {
        String owner=id();
        if(db.update("update notify_task set state='SENDING',lease_owner=?,lease_until=?,attempts=attempts+1,updated_at=? where id=? and state='PENDING'",
            owner,now()+30000,now(),id)!=1) return null;
        audit(tenantOf(id),id,"system","CLAIM",null);
        return owner;
    }
    private String tenantOf(String id) {
        return db.queryForObject("select tenant from notify_task where id=?",String.class,id);
    }
    @Transactional
    public void finish(String id,String owner,String state) {
        if(!Set.of("DELIVERED","UNKNOWN","LOG_ONLY","SUPPRESSED","PENDING","DEAD").contains(state)) throw new IllegalArgumentException();
        if(db.update("update notify_task set state=?,lease_owner=null,lease_until=0,updated_at=? where id=? and state='SENDING' and lease_owner=? and lease_until>?",
            state,now(),id,owner,now())==1) audit(tenantOf(id),id,"system",state,null);
    }
    public void validationFailed(String id,String owner) {
        db.update("update notify_task set failures=failures+1 where id=? and state='SENDING' and lease_owner=?",id,owner);
        int failures=db.queryForObject("select failures from notify_task where id=?",Integer.class,id);
        finish(id,owner,failures>=3?"DEAD":"PENDING");
    }
    public void dead(Event e,String reason) {
        if(!e.valid()) return;
        String key=e.tenant()+":"+e.eventId();
        // UUID key keeps the unique event identity bounded.
        key=UUID.nameUUIDFromBytes(key.getBytes(java.nio.charset.StandardCharsets.UTF_8)).toString();
        try { db.update("insert into notify_dead(id,tenant,event_id,reason,updated_at) values(?,?,?,?,?)",key,e.tenant(),e.eventId(),reason,now()); }
        catch(DuplicateKeyException ignored) {}
    }
    public List<Map<String,Object>> deadLetters(String tenant) {
        return db.query("select id,event_id,reason,updated_at from notify_dead where tenant=? order by updated_at desc",(rs,n)->
            Map.<String,Object>of("id",rs.getString(1),"eventId",rs.getString(2),"reason",rs.getString(3),"updatedAt",rs.getLong(4)),tenant);
    }
    @Transactional
    public void resolve(String tenant,String id,String actor,String decision,String evidence) {
        if(!Contracts.id(id)||!Contracts.id(actor)||evidence==null||!evidence.matches("[A-Za-z0-9_-]{3,80}"))
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"核查依据格式错误");
        String next=switch(decision==null?"":decision) { case "DELIVERED" -> "DELIVERED";case "RETRY" -> "PENDING";default -> throw new ResponseStatusException(HttpStatus.BAD_REQUEST); };
        int count=db.update("update notify_task set state=?,failures=0,lease_until=0,lease_owner=null,updated_at=? where tenant=? and id=? and (state in ('UNKNOWN','DEAD','LOG_ONLY')) and lease_until<=? and (?='PENDING' or state='UNKNOWN')",
            next,now(),tenant,id,now(),next);
        if(count!=1) throw new ResponseStatusException(HttpStatus.CONFLICT,"Task is not eligible");
        // Free-form evidence is deliberately excluded from audit to avoid sensitive content.
        audit(tenant,id,actor,"MANUAL_"+decision,evidence);
    }

    public String deadEvent(String tenant,String id) {
        var rows=db.query("select event_id from notify_dead where tenant=? and id=?",(rs,n)->rs.getString(1),tenant,id);
        if(rows.isEmpty()) throw new ResponseStatusException(HttpStatus.NOT_FOUND);
        return rows.getFirst();
    }
    @Transactional
    public void recoverDead(String tenant,String id,String actor,Event event,Risk risk) {
        var rows=db.query("select event_id from notify_dead where tenant=? and id=? for update",(rs,n)->rs.getString(1),tenant,id);
        if(rows.isEmpty()||!rows.getFirst().equals(event.eventId())||!tenant.equals(event.tenant()))
            throw new ResponseStatusException(HttpStatus.CONFLICT);
        accept(event,risk);
        for(String member:risk.recipients()) {
            db.update("update notify_task set state='PENDING',failures=0,updated_at=? where tenant=? and event_id=? and recipient=? and state='SUPPRESSED'",
                now(),tenant,event.eventId(),member);
        }
        reconcileDuty(event,risk);
        clearDead(tenant,id,actor);
    }
    public void clearDead(String tenant,String id,String actor) {
        if(db.update("delete from notify_dead where tenant=? and id=?",tenant,id)!=1)
            throw new ResponseStatusException(HttpStatus.CONFLICT);
        audit(tenant,id,actor,"MANUAL_REQUEUE",null);
    }

    public void importRow(HistoryImport.Row row) {
        try {
            db.update("insert into notify_task(id,tenant,event_id,recipient,state,attempts,lease_until,updated_at) values(?,?,?,?,?,0,0,?)",
                id(),row.tenant(),row.eventId(),row.recipient(),row.state(),now());
        } catch(DuplicateKeyException duplicate) {
            String existing=db.queryForObject("select state from notify_task where tenant=? and event_id=? and recipient=?",
                String.class,row.tenant(),row.eventId(),row.recipient());
            if(!existing.equals(row.state())) throw new ResponseStatusException(HttpStatus.CONFLICT,"Conflicting history");
        }
    }

    public boolean hasEvent(Event e) {
        return db.queryForObject("select count(*) from notify_event where tenant=? and event_id=?",Integer.class,e.tenant(),e.eventId())>0;
    }
    public void poison() {
        db.update("insert into notify_poison(id,at_time,reason) values(?,?,?)",id(),now(),"INVALID_ENVELOPE");
    }
    public String startProbe(String tenant,String actor) {
        if(!Contracts.id(tenant)||!Contracts.id(actor)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        String probe=id();long at=now();
        db.update("insert into notify_probe(id,tenant,actor,state,created_at,updated_at) values(?,?,?,'STARTED',?,?)",
            probe,tenant,actor,at,at);
        return probe;
    }
    public void finishProbe(String tenant,String probe,String state) {
        if(!Set.of("LOOPBACK_ACCEPTED","UNKNOWN").contains(state)) throw new IllegalArgumentException();
        db.update("update notify_probe set state=?,updated_at=? where tenant=? and id=? and state='STARTED'",
            state,now(),tenant,probe);
    }
}
