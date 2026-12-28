package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.care.AgentPort.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.TransactionDefinition;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;

@Service
public class CareStore {
    private final JdbcTemplate db;
    private final TransactionTemplate tx, independent;
    private final ObjectMapper json;
    private final boolean p4;
    private final java.util.function.LongSupplier clock;
    private static final long LEASE_MS=180_000;
    @org.springframework.beans.factory.annotation.Autowired
    public CareStore(JdbcTemplate db,PlatformTransactionManager manager,ObjectMapper json,
            @org.springframework.beans.factory.annotation.Value("${solace.p3-enabled:false}") boolean p3,
            @org.springframework.beans.factory.annotation.Value("${solace.p4-enabled:false}") boolean p4) {
        this(db,manager,json,System::currentTimeMillis,p3 && p4);
    }
    CareStore(JdbcTemplate db,PlatformTransactionManager manager,ObjectMapper json) {
        this(db,manager,json,System::currentTimeMillis,true);
    }
    CareStore(JdbcTemplate db,PlatformTransactionManager manager,ObjectMapper json,java.util.function.LongSupplier clock) {
        this(db,manager,json,clock,true);
    }
    private CareStore(JdbcTemplate db,PlatformTransactionManager manager,ObjectMapper json,java.util.function.LongSupplier clock,boolean p4) {
        this.db=db;this.json=json;this.clock=clock;this.p4=p4;
        tx=new TransactionTemplate(manager); independent=new TransactionTemplate(manager);
        independent.setPropagationBehavior(TransactionDefinition.PROPAGATION_REQUIRES_NEW);
    }
    private long now() { return clock.getAsLong(); }
    private static ResponseStatusException error(HttpStatus status,String message) { return new ResponseStatusException(status,message); }
    static String id() { return UUID.randomUUID().toString().replace("-",""); }
    static String hash(String value) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.UTF_8))); }
        catch(Exception e) { throw new IllegalStateException(e); }
    }
    private String encode(Object o) { return json.writeValueAsString(o); }
    private Result decode(Map<String,Object> row) {
        try { return new Result((String)row.get("answer_text"),json.readValue((String)row.get("evidence_json"),Evidence[].class)==null
                ? List.of() : Arrays.asList(json.readValue((String)row.get("evidence_json"),Evidence[].class)),
                (String)row.get("report_text"),null); }
        catch(Exception e) { throw new IllegalStateException("Invalid stored receipt",e); }
    }
    private List<Map<String,Object>> rows(String sql,Object...args) { return db.queryForList(sql,args); }
    public record Claim(String tenant,String member,String session,String run,String owner,long version,Input input,Result replay) {}
    public Claim begin(Session identity,String session,String run,String text,String model,boolean cloud) {
        String tenant=identity.tenantId(),member=identity.memberId();
        boolean fresh=session==null || session.isBlank();
        String sid=fresh ? hash(tenant+"\n"+member+"\n"+run).substring(0,32) : session;
        String digest=hash(text);
        for(int retry=0;;retry++) {
            try { return tx.execute(st->{
                var turns=rows("select * from care_turn where tenant=? and member_id=? and run_id=?",tenant,member,run);
                if(!turns.isEmpty()) {
                    var t=turns.getFirst();
                    if(!sid.equals(t.get("session_id")) || !digest.equals(t.get("digest")) || !model.equals(t.get("model_path"))
                        || ((Number)t.get("cloud_allowed")).intValue()!=(cloud?1:0)) throw error(HttpStatus.CONFLICT,"Run identity conflict");
                }
                var sessions=rows("select * from care_session where tenant=? and member_id=? and session_id=? for update",tenant,member,sid);
                if(sessions.isEmpty()) {
                    if(!fresh || !turns.isEmpty()) throw error(HttpStatus.NOT_FOUND,"Session not found");
                    var grant=identity.roles().stream().filter(r->"STUDENT".equals(r.role())).findFirst().orElseThrow();
                    db.update("insert into care_session(tenant,member_id,session_id,campus,department,version_num,lease_until,hidden,created_at) values(?,?,?,?,?,0,0,0,?)",
                        tenant,member,sid,grant.campusId(),grant.departmentId(),now());
                    sessions=rows("select * from care_session where tenant=? and member_id=? and session_id=? for update",tenant,member,sid);
                }
                var s=sessions.getFirst();
                if(((Number)s.get("hidden")).intValue()!=0) throw error(HttpStatus.NOT_FOUND,"Session not found");
                // Re-read after the session lock to observe a concurrent completion.
                turns=rows("select * from care_turn where tenant=? and member_id=? and run_id=?",tenant,member,run);
                if(!turns.isEmpty()) {
                    var t=turns.getFirst();
                    if(!sid.equals(t.get("session_id")) || !digest.equals(t.get("digest")) || !model.equals(t.get("model_path"))
                        || ((Number)t.get("cloud_allowed")).intValue()!=(cloud?1:0)) throw error(HttpStatus.CONFLICT,"Run identity conflict");
                    if("DONE".equals(t.get("state"))) return new Claim(tenant,member,sid,run,"",0,null,decode(t));
                }
                if(((Number)s.get("lease_until")).longValue()>now()) throw error(HttpStatus.CONFLICT,"Session is busy");
                String owner=id(); long version=((Number)s.get("version_num")).longValue()+1;
                db.update("update care_session set version_num=?,lease_owner=?,lease_until=? where tenant=? and member_id=? and session_id=?",
                    version,owner,now()+LEASE_MS,tenant,member,sid);
                if(turns.isEmpty()) db.update("insert into care_turn(tenant,member_id,run_id,session_id,digest,model_path,cloud_allowed,user_text,state,created_at) values(?,?,?,?,?,?,?,?,?,?)",
                    tenant,member,run,sid,digest,model,cloud?1:0,text,"RUNNING",now());
                else db.update("update care_turn set state='RUNNING' where tenant=? and member_id=? and run_id=?",tenant,member,run);
                var memories=rows("select content_text from care_memory where tenant=? and member_id=? order by created_at desc",tenant,member)
                    .stream().map(r->(String)r.get("content_text")).toList();
                var history=new ArrayList<Message>();
                for(var r:rows("select user_text,answer_text from care_turn where tenant=? and member_id=? and session_id=? and state='DONE' order by completed_version,created_at,run_id",tenant,member,sid)) {
                    history.add(new Message("user",(String)r.get("user_text"))); history.add(new Message("assistant",(String)r.get("answer_text")));
                }
                int covered=((Number)s.get("summary_covered")).intValue();
                if(covered<0 || covered%2!=0 || covered>history.size())
                    throw new IllegalStateException("Invalid summary coverage");
                history=new ArrayList<>(history.subList(covered,history.size()));
                var input=new Input(tenant,member,sid,run,text,model,cloud,String.join("\n",memories),Objects.toString(s.get("summary_text"),""),List.copyOf(history));
                return new Claim(tenant,member,sid,run,owner,version,input,null);
            }); } catch(DuplicateKeyException e) { if(retry>=2) throw e; }
        }
    }
    // Only the live session owner may access resumable node results.
    private void lockClaim(Claim c) {
        var owner=rows("select lease_until from care_session where tenant=? and member_id=? and session_id=? and version_num=? and lease_owner=? and hidden=0 for update",
                c.tenant,c.member,c.session,c.version,c.owner);
        if(owner.size()!=1 || ((Number)owner.getFirst().get("lease_until")).longValue()<=now())
            throw error(HttpStatus.CONFLICT,"Checkpoint lease lost");
    }
    Optional<String> restore(Claim c,String node,String key) {
        return tx.execute(st->{
            lockClaim(c);
            return db.queryForList("select node_value from care_checkpoint where tenant=? and member_id=? and session_id=? and run_id=? and node_name=? and input_key=? and expires_at>?",
                    String.class,c.tenant,c.member,c.session,c.run,node,key,now()).stream().findFirst();
        });
    }
    void checkpoint(Claim c,String node,String key,String value) {
        if(!node.matches("[a-zA-Z0-9_.:-]{1,64}") || !key.matches("[a-f0-9]{64}") || value.length()>8192)
            throw new IllegalArgumentException("Invalid checkpoint");
        tx.executeWithoutResult(st->{
            lockClaim(c);
            db.update("delete from care_checkpoint where tenant=? and member_id=? and session_id=? and run_id=? and node_name=?",
                    c.tenant,c.member,c.session,c.run,node);
            db.update("insert into care_checkpoint(tenant,member_id,session_id,run_id,node_name,input_key,node_value,expires_at) values(?,?,?,?,?,?,?,?)",
                    c.tenant,c.member,c.session,c.run,node,key,value,now()+900_000L);
        });
    }
    @org.springframework.scheduling.annotation.Scheduled(fixedDelay=300000)
    public void expireCheckpoints() {
        db.update("delete from care_checkpoint where expires_at<=?",now());
    }
    public void risk(Claim c,String source) {
        if(source==null || !Set.of("rule","rules","classification","classifier","intent","selector","review").contains(source.toLowerCase(Locale.ROOT)))
            throw new IllegalArgumentException("Unknown risk source");
        try { independent.executeWithoutResult(st->{
            if(!rows("select event_id from care_risk where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run).isEmpty()) return;
            String event=id(); long time=now();
            db.update("insert into care_risk(tenant,member_id,run_id,event_id,source_name,created_at,case_state) values(?,?,?,?,?,?,?)",
                c.tenant,c.member,c.run,event,source,time,"PENDING");
            db.update("insert into care_outbox(event_id,tenant,event_type,schema_version,state,created_at) values(?,?,?,1,'PENDING',?)",
                event,c.tenant,"CARE_RISK_REGISTERED",time);
            db.update("update care_recovery_review set state='RESOLVED' where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run);
            audit(c.tenant,"system","RISK_REGISTERED",event);
        }); } catch(DuplicateKeyException e) {
            if(rows("select event_id from care_risk where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run).isEmpty()) throw e;
        }
    }
    public boolean renew(Claim c) {
        return db.update("update care_session set lease_until=? where tenant=? and member_id=? and session_id=? and version_num=? and lease_owner=? and lease_until>? and hidden=0",
            now()+LEASE_MS,c.tenant,c.member,c.session,c.version,c.owner,now())==1;
    }
    public void complete(Claim c,Result result) { complete(c,result,new RunTrace()); }
    void complete(Claim c,Result result,RunTrace trace) {
        tx.executeWithoutResult(st->{
            int covered=result.coveredMessages();
            if(covered<0 || covered%2!=0 || covered>c.input().history().size()
                    || (covered>0 && (result.summary()==null || result.summary().isBlank())))
                throw new IllegalArgumentException("Summary must cover complete prior turns");
            int changed=db.update("update care_session set summary_text=case when summary_covered>0 and ?=0 then summary_text else ? end,summary_covered=summary_covered+?,lease_owner=null,lease_until=0 where tenant=? and member_id=? and session_id=? and version_num=? and lease_owner=? and lease_until>? and hidden=0",
                covered,result.summary(),covered,c.tenant,c.member,c.session,c.version,c.owner,now());
            if(changed!=1) throw error(HttpStatus.CONFLICT,"Lease expired");
            if(db.update("update care_turn set state='DONE',completed_version=?,answer_text=?,evidence_json=?,report_text=? where tenant=? and member_id=? and run_id=? and session_id=? and state='RUNNING'",
                c.version,result.answer(),encode(result.evidence()==null?List.of():result.evidence()),result.report(),c.tenant,c.member,c.run,c.session)!=1)
                throw error(HttpStatus.CONFLICT,"Turn no longer active");
            for(var r:rows("select * from care_risk where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run)) {
                String event=(String)r.get("event_id");
                var s=rows("select campus,department from care_session where tenant=? and member_id=? and session_id=?",c.tenant,c.member,c.session).getFirst();
                ensureCase(c.tenant,c.member,c.run,event,s);
            }
            if(c.input()!=null) {
                var explicit=java.util.regex.Pattern.compile("^\\s*(?:请记住|记住)[：:]\\s*(.{1,1000})$",java.util.regex.Pattern.DOTALL).matcher(c.input().text());
                if(explicit.matches()) remember(c.tenant,c.member,explicit.group(1).strip());
            }
            db.update("update care_recovery_review set state='RESOLVED' where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run);
            db.update("delete from care_checkpoint where tenant=? and member_id=? and run_id=?",c.tenant,c.member,c.run);
            String traceId=id();
            db.update("insert into care_run_trace(trace_id,tenant,member_id,session_id,run_id,created_at) values(?,?,?,?,?,?)",
                    traceId,c.tenant,c.member,c.session,c.run,now());
            int ordinal=0;
            for(var step:trace.steps) db.update("insert into care_trace_step(trace_id,ordinal_num,stage,outcome) values(?,?,?,?)",
                    traceId,++ordinal,step.stage(),step.outcome());
            audit(c.tenant,c.member,"TURN_COMPLETED",c.run);
        });
    }
    private void ensureCase(String t,String m,String run,String event,Map<String,Object> session) {
        var turn=rows("select session_id from care_turn where tenant=? and member_id=? and run_id=?",t,m,run);
        if(turn.isEmpty()) throw error(HttpStatus.CONFLICT,"Risk turn missing");
        String sid=(String)turn.getFirst().get("session_id");
        // Serialize case selection on the same session row used by turn ownership.
        rows("select session_id from care_session where tenant=? and member_id=? and session_id=? for update",t,m,sid);
        rows("select event_id from care_risk where tenant=? and event_id=? for update",t,event);
        if(!p4) {
            if(rows("select case_id from care_case where tenant=? and case_id=?",t,event).isEmpty())
                db.update("insert into care_case(tenant,case_id,member_id,run_id,campus,department,state,created_at) values(?,?,?,?,?,?,'PENDING_ASSIGNMENT',?)",
                    t,event,m,run,session.get("campus"),session.get("department"),now());
            db.update("update care_risk set case_state='CREATED' where tenant=? and event_id=?",t,event);
            return;
        }
        // V1 cases used the event ID as case ID. Attach their immutable links lazily
        // while holding the session lock, without changing their state or assignment.
        for(var old:rows("select c.case_id,c.run_id from care_case c join care_turn t on c.tenant=t.tenant and c.member_id=t.member_id and c.run_id=t.run_id left join care_case_session cs on cs.tenant=c.tenant and cs.case_id=c.case_id where c.tenant=? and c.member_id=? and t.session_id=? and cs.case_id is null",t,m,sid)) {
            String oldCase=(String)old.get("case_id"),oldRun=(String)old.get("run_id");
            db.update("insert into care_case_session(tenant,case_id,member_id,session_id) values(?,?,?,?)",t,oldCase,m,sid);
            var oldRisk=rows("select event_id from care_risk where tenant=? and member_id=? and run_id=?",t,m,oldRun);
            if(!oldRisk.isEmpty()) db.update("insert into care_case_event(tenant,event_id,case_id,member_id,run_id) values(?,?,?,?,?)",
                t,oldRisk.getFirst().get("event_id"),oldCase,m,oldRun);
        }
        if(!rows("select case_id from care_case_event where tenant=? and event_id=?",t,event).isEmpty()) return;
        String caseId;
        var existing=rows("select case_id from care_case where tenant=? and member_id=? and run_id=?",t,m,run);
        if(!existing.isEmpty()) {
            caseId=(String)existing.getFirst().get("case_id");
        } else {
            var open=rows("select c.case_id from care_case c join care_case_session cs on c.tenant=cs.tenant and c.case_id=cs.case_id where cs.tenant=? and cs.member_id=? and cs.session_id=? and c.state<>'CLOSED' order by c.created_at desc",t,m,sid);
            caseId=open.isEmpty()?event:(String)open.getFirst().get("case_id");
            if(open.isEmpty()) {
                db.update("insert into care_case(tenant,case_id,member_id,run_id,campus,department,state,created_at) values(?,?,?,?,?,?,'PENDING_ASSIGNMENT',?)",
                    t,caseId,m,run,session.get("campus"),session.get("department"),now());
                audit(t,"system","CASE_CREATED",caseId);
            }
        }
        if(rows("select case_id from care_case_session where tenant=? and case_id=?",t,caseId).isEmpty())
            db.update("insert into care_case_session(tenant,case_id,member_id,session_id) values(?,?,?,?)",t,caseId,m,sid);
        db.update("insert into care_case_event(tenant,event_id,case_id,member_id,run_id) values(?,?,?,?,?)",t,event,caseId,m,run);
        db.update("update care_risk set case_state='CREATED' where tenant=? and event_id=?",t,event);
        audit(t,"system","RISK_CASE_LINKED",event);
    }
    /** Unknown interrupted checks require review. No risk is inferred from an interruption. */
    public void reviewInterrupted() {
        var candidates=rows("select t.tenant,t.member_id,t.run_id from care_turn t join care_session s on t.tenant=s.tenant and t.member_id=s.member_id and t.session_id=s.session_id left join care_risk r on t.tenant=r.tenant and t.member_id=r.member_id and t.run_id=r.run_id where r.event_id is null and (t.state='RETRY' or (t.state='RUNNING' and s.lease_until<=?))",now());
        for(var r:candidates) {
            try {
                tx.executeWithoutResult(st->{
                    var turns=rows("select state,session_id from care_turn where tenant=? and member_id=? and run_id=?",r.get("tenant"),r.get("member_id"),r.get("run_id"));
                    if(turns.isEmpty()) return;
                    var session=rows("select lease_until from care_session where tenant=? and member_id=? and session_id=? for update",
                        r.get("tenant"),r.get("member_id"),turns.getFirst().get("session_id"));
                    turns=rows("select state from care_turn where tenant=? and member_id=? and run_id=? for update",r.get("tenant"),r.get("member_id"),r.get("run_id"));
                    if(session.isEmpty() || turns.isEmpty() || !Set.of("RUNNING","RETRY").contains(turns.getFirst().get("state"))
                        || ("RUNNING".equals(turns.getFirst().get("state")) && ((Number)session.getFirst().get("lease_until")).longValue()>now())
                        || !rows("select event_id from care_risk where tenant=? and member_id=? and run_id=?",r.get("tenant"),r.get("member_id"),r.get("run_id")).isEmpty()) return;
                    if(rows("select run_id from care_recovery_review where tenant=? and member_id=? and run_id=?",r.get("tenant"),r.get("member_id"),r.get("run_id")).isEmpty())
                        db.update("insert into care_recovery_review(tenant,member_id,run_id,state,created_at) values(?,?,?,'REVIEW',?)",
                            r.get("tenant"),r.get("member_id"),r.get("run_id"),now());
                });
            } catch(DuplicateKeyException ignored) { }
        }
    }
    public void recoverCases() {
        for(var r:rows("select r.tenant,r.member_id,r.run_id,r.event_id,t.session_id from care_risk r join care_turn t on r.tenant=t.tenant and r.member_id=t.member_id and r.run_id=t.run_id join care_session s on s.tenant=t.tenant and s.member_id=t.member_id and s.session_id=t.session_id where r.case_state='PENDING' and (t.state<>'RUNNING' or s.lease_until<=?)",now())) {
            tx.executeWithoutResult(st->{
                var session=rows("select campus,department from care_session where tenant=? and member_id=? and session_id=?",r.get("tenant"),r.get("member_id"),r.get("session_id")).getFirst();
                ensureCase((String)r.get("tenant"),(String)r.get("member_id"),(String)r.get("run_id"),(String)r.get("event_id"),session);
            });
        }
    }
    public void abandon(Claim c) {
        tx.executeWithoutResult(st->{
            if(db.update("update care_session set lease_owner=null,lease_until=0 where tenant=? and member_id=? and session_id=? and version_num=? and lease_owner=?",
                c.tenant,c.member,c.session,c.version,c.owner)==1)
                db.update("update care_turn set state='RETRY' where tenant=? and member_id=? and run_id=? and state='RUNNING'",c.tenant,c.member,c.run);
        });
    }
    void audit(String tenant,String actor,String action,String resource) {
        db.update("insert into care_audit(audit_id,tenant,actor,action_name,resource_id,created_at) values(?,?,?,?,?,?)",id(),tenant,actor,action,resource,now());
    }
    public List<Map<String,Object>> sessions(String t,String m) {
        return rows("select session_id,created_at from care_session where tenant=? and member_id=? and hidden=0 order by created_at desc",t,m)
            .stream().map(r->Map.<String,Object>of("sessionId",r.get("session_id"),"title","支持会话",
                "createdAt",instant(r.get("created_at")),"updatedAt",instant(r.get("created_at")))).toList();
    }
    public List<Map<String,Object>> messages(String t,String m,String s) {
        requireSession(t,m,s);
        var out=new ArrayList<Map<String,Object>>();
        for(var r:rows("select run_id,user_text,answer_text,created_at from care_turn where tenant=? and member_id=? and session_id=? and state='DONE' order by completed_version,created_at,run_id",t,m,s)) {
            String run=(String)r.get("run_id");
            out.add(Map.of("id",run+"-user","runId",run,"role","user","content",r.get("user_text"),"createdAt",instant(r.get("created_at"))));
            out.add(Map.of("id",run+"-assistant","runId",run,"role","assistant","content",r.get("answer_text"),"createdAt",instant(r.get("created_at"))));
        }
        return out;
    }
    private void requireSession(String t,String m,String s) {
        if(rows("select session_id from care_session where tenant=? and member_id=? and session_id=? and hidden=0",t,m,s).isEmpty())
            throw error(HttpStatus.NOT_FOUND,"Session not found");
    }
    public void hide(String t,String m,String s) {
        tx.executeWithoutResult(st->{
            if(db.update("update care_session set hidden=1,version_num=version_num+1,lease_until=0,lease_owner=null,summary_text=null,summary_covered=0 where tenant=? and member_id=? and session_id=? and hidden=0",t,m,s)!=1)
                throw error(HttpStatus.NOT_FOUND,"Session not found");
            db.update("delete from care_feedback where tenant=? and member_id=? and run_id in (select run_id from care_turn where tenant=? and member_id=? and session_id=?)",t,m,t,m,s);
            db.update("update care_turn set state='HIDDEN',user_text='',answer_text=null,evidence_json=null,report_text=null where tenant=? and member_id=? and session_id=?",t,m,s);
            db.update("delete from care_checkpoint where tenant=? and member_id=? and session_id=?",t,m,s);
            db.update("delete from care_trace_step where trace_id in (select trace_id from care_run_trace where tenant=? and member_id=? and session_id=?)",t,m,s);
            db.update("delete from care_run_trace where tenant=? and member_id=? and session_id=?",t,m,s);
            audit(t,m,"SESSION_HIDDEN",s);
        });
    }
    private String instant(Object value) { return java.time.Instant.ofEpochMilli(((Number)value).longValue()).toString(); }
    public List<Map<String,Object>> memories(String t,String m) {
        return rows("select memory_id,content_text,created_at from care_memory where tenant=? and member_id=? order by created_at desc",t,m)
            .stream().map(r->Map.<String,Object>of("id",r.get("memory_id"),"content",r.get("content_text"),"summary",r.get("content_text"),
                "type","PREFERENCE","confidence",1.0,"createdAt",instant(r.get("created_at")))).toList();
    }
    public Map<String,Object> remember(String t,String m,String content) {
        long id=UUID.randomUUID().getMostSignificantBits() & ((1L<<53)-1);
        long time=now();
        tx.executeWithoutResult(st->{
            db.update("insert into care_memory(tenant,member_id,memory_id,content_text,created_at) values(?,?,?,?,?)",t,m,id,content,time);
            audit(t,m,"MEMORY_CREATED",Long.toString(id));
        });
        return Map.of("id",id,"type","PREFERENCE","summary",content,"evidence",content,"confidence",1.0,
            "createdAt",java.time.Instant.ofEpochMilli(time).toString(),"updatedAt",java.time.Instant.ofEpochMilli(time).toString(),
            "lastSeenAt",java.time.Instant.ofEpochMilli(time).toString());
    }
    public Map<String,Object> generateReport(String t,String m,String run) {
        return tx.execute(st->{
            var found=rows("select answer_text,report_text from care_turn where tenant=? and member_id=? and run_id=? and state='DONE' for update",t,m,run);
            if(found.isEmpty()) throw error(HttpStatus.NOT_FOUND,"Run not found");
            var row=found.getFirst();
            String report=(String)row.get("report_text");
            if(report==null || report.isBlank()) {
                report="对话支持记录（供本人回顾，非诊断）\n"+Objects.toString(row.get("answer_text"),"");
                db.update("update care_turn set report_text=? where tenant=? and member_id=? and run_id=?",report,t,m,run);
                audit(t,m,"REPORT_CREATED",run);
            }
            return Map.of("runId",run,"report",report);
        });
    }
    public void deleteMemory(String t,String m,long id) {
        tx.executeWithoutResult(st->{
            if(db.update("delete from care_memory where tenant=? and member_id=? and memory_id=?",t,m,id)!=1) throw error(HttpStatus.NOT_FOUND,"Memory not found");
            db.update("update care_session set summary_text=null,summary_covered=0,version_num=version_num+1,lease_until=0,lease_owner=null where tenant=? and member_id=?",t,m);
            db.update("delete from care_checkpoint where tenant=? and member_id=?",t,m);
            db.update("update care_turn set state='RETRY' where tenant=? and member_id=? and state='RUNNING'",t,m);
            audit(t,m,"MEMORY_DELETED",Long.toString(id));
        });
    }
    public List<Map<String,Object>> reports(String t,String m) {
        return rows("select run_id,session_id,report_text,created_at from care_turn where tenant=? and member_id=? and state='DONE' and nullif(trim(report_text),'') is not null order by created_at desc",t,m);
    }
    public Map<String,Object> evidence(String t,String m,String run,String evidenceId) {
        var rows=rows("select evidence_json from care_turn where tenant=? and member_id=? and run_id=? and state='DONE'",t,m,run);
        if(rows.isEmpty()) throw error(HttpStatus.NOT_FOUND,"Evidence not found");
        try {
            for(Evidence e:json.readValue((String)rows.getFirst().get("evidence_json"),Evidence[].class))
                if(e.id().equals(evidenceId)) return Map.of("id",e.id(),"title",e.title(),"text",e.text());
        } catch(Exception e) { throw new IllegalStateException(e); }
        throw error(HttpStatus.NOT_FOUND,"Evidence not found");
    }
    public List<Map<String,Object>> export(String t,String m) {
        return rows("select r.run_id,r.session_id,r.user_text,r.answer_text,r.evidence_json,r.report_text from care_turn r join care_session s on r.tenant=s.tenant and r.member_id=s.member_id and r.session_id=s.session_id where r.tenant=? and r.member_id=? and r.state='DONE' and s.hidden=0",t,m);
    }
    public void feedback(String t,String m,String run,String value) {
        tx.executeWithoutResult(st->{
            if(rows("select run_id from care_turn where tenant=? and member_id=? and run_id=? and state='DONE' for update",t,m,run).isEmpty()) throw error(HttpStatus.NOT_FOUND,"Run not found");
            if(db.update("update care_feedback set feedback_text=? where tenant=? and member_id=? and run_id=?",value,t,m,run)==0)
                db.update("insert into care_feedback(tenant,member_id,run_id,feedback_text) values(?,?,?,?)",t,m,run,value);
        });
    }
}
