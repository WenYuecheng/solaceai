package com.solaceai.care;

import org.springframework.stereotype.Component;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.jdbc.core.JdbcTemplate;
import java.util.*;

/** Offline, explicit mapped export import. All rows and the batch receipt share one transaction. */
@Component
public class CareImport {
    public record SessionRow(String tenant,String member,String session,String campus,String department,String summary,boolean hidden,long createdAt) {}
    public record TurnRow(String tenant,String member,String session,String run,String text,String model,boolean cloud,
                          String state,String answer,List<AgentPort.Evidence> evidence,String report,long createdAt) {}
    public record MemoryRow(String tenant,String member,long id,String content,long createdAt) {}
    public record RiskRow(String tenant,String member,String run,String event,String source,String outboxState,long createdAt) {}
    public record CaseRow(String tenant,String member,String run,String event,String campus,String department,String assignee,String state,long createdAt) {}
    public record NoteRow(String tenant,String event,String id,String actor,String text,long createdAt) {}
    public record FeedbackRow(String tenant,String member,String run,String text) {}
    public record AuditRow(String id,String tenant,String actor,String action,String resource,long createdAt) {}
    public record Manifest(String batchId,Map<String,Integer> counts,List<SessionRow> sessions,List<TurnRow> turns,
                           List<MemoryRow> memories,List<RiskRow> risks,List<CaseRow> cases,List<NoteRow> notes,
                           List<FeedbackRow> feedback,List<AuditRow> audit) {}
    private final JdbcTemplate db;
    private final TransactionTemplate tx;
    private final tools.jackson.databind.ObjectMapper json;
    public CareImport(JdbcTemplate db,PlatformTransactionManager manager,tools.jackson.databind.ObjectMapper json) {
        this.db=db;this.tx=new TransactionTemplate(manager);this.json=json;
    }
    private static void require(boolean condition) { if(!condition) throw new IllegalArgumentException("Invalid care import manifest"); }
    private static void identifier(String value) { require(value!=null && value.matches("[A-Za-z0-9_-]{1,100}")); }
    public void apply(Manifest m,String checksum,boolean commit) {
        require(m!=null && checksum!=null && checksum.matches("[a-f0-9]{64}")); identifier(m.batchId());
        require(m.counts()!=null && m.sessions()!=null && m.turns()!=null && m.memories()!=null && m.risks()!=null && m.cases()!=null && m.notes()!=null && m.feedback()!=null && m.audit()!=null);
        require(m.counts().equals(Map.of("sessions",m.sessions().size(),"turns",m.turns().size(),"memories",m.memories().size(),
            "risks",m.risks().size(),"cases",m.cases().size(),"notes",m.notes().size(),"feedback",m.feedback().size(),"audit",m.audit().size())));
        tx.executeWithoutResult(st->{
            var existing=db.queryForList("select checksum from care_import where batch_id=?",String.class,m.batchId());
            if(!existing.isEmpty()) {
                require(checksum.equals(existing.getFirst()));
                if(!commit) st.setRollbackOnly();
                return;
            }
            Set<List<String>> sessions=new HashSet<>(), turns=new HashSet<>(), risks=new HashSet<>(), cases=new HashSet<>();
            Set<List<String>> hidden=new HashSet<>();
            for(var r:m.sessions()) {
                identifier(r.tenant());identifier(r.member());identifier(r.session());
                require(sessions.add(List.of(r.tenant(),r.member(),r.session())));
                require(r.createdAt()>0);
                if(r.hidden()) hidden.add(List.of(r.tenant(),r.member(),r.session()));
                db.update("insert into care_session(tenant,member_id,session_id,campus,department,summary_text,version_num,lease_until,hidden,created_at) values(?,?,?,?,?,?,0,0,?,?)",
                    r.tenant(),r.member(),r.session(),r.campus(),r.department(),r.hidden()?null:r.summary(),r.hidden()?1:0,r.createdAt());
            }
            for(var r:m.turns()) {
                identifier(r.tenant());identifier(r.member());identifier(r.run());
                require(sessions.contains(List.of(r.tenant(),r.member(),r.session())));
                require(turns.add(List.of(r.tenant(),r.member(),r.run())));
                require(r.text()!=null && Set.of("local","cloud").contains(r.model()) && (!r.model().equals("cloud") || r.cloud()));
                require(Set.of("DONE","RETRY","RUNNING","HIDDEN").contains(r.state()) && r.createdAt()>0);
                require(!r.state().equals("DONE") || r.answer()!=null);
                if(Set.of("RUNNING","RETRY").contains(r.state())) {
                    require(r.run().matches("[a-fA-F0-9]{32}") && !r.text().isBlank() && r.text().length()<=8192);
                }
                String state=hidden.contains(List.of(r.tenant(),r.member(),r.session())) ? "HIDDEN" : r.state().equals("RUNNING") ? "RETRY" : r.state();
                db.update("insert into care_turn(tenant,member_id,run_id,session_id,digest,model_path,cloud_allowed,user_text,state,answer_text,evidence_json,report_text,created_at) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    r.tenant(),r.member(),r.run(),r.session(),CareStore.hash(r.text()),r.model(),r.cloud()?1:0,
                    state.equals("HIDDEN")?"":r.text(),state,state.equals("HIDDEN")?null:r.answer(),
                    state.equals("HIDDEN")?null:json.writeValueAsString(r.evidence()==null?List.of():r.evidence()),
                    state.equals("HIDDEN")?null:r.report(),r.createdAt());
            }
            for(var r:m.memories()) {
                identifier(r.tenant());identifier(r.member());require(r.id()>0 && r.id()<=9007199254740991L && r.content()!=null && r.createdAt()>0);
                db.update("insert into care_memory(tenant,member_id,memory_id,content_text,created_at) values(?,?,?,?,?)",
                    r.tenant(),r.member(),r.id(),r.content(),r.createdAt());
            }
            for(var r:m.risks()) {
                identifier(r.event());require(turns.contains(List.of(r.tenant(),r.member(),r.run())));
                require(risks.add(List.of(r.tenant(),r.member(),r.run())));
                require(Set.of("rule","classifier","selector","review","classification","intent","rules").contains(r.source()));
                require(Set.of("PENDING","PUBLISHED","ACKNOWLEDGED","REVIEW").contains(r.outboxState()) && r.createdAt()>0);
                db.update("insert into care_risk(tenant,member_id,run_id,event_id,source_name,created_at,case_state) values(?,?,?,?,?,?,'PENDING')",
                    r.tenant(),r.member(),r.run(),r.event(),r.source(),r.createdAt());
                db.update("insert into care_outbox(event_id,tenant,event_type,schema_version,state,created_at) values(?,?,'CARE_RISK_REGISTERED',1,?,?)",
                    r.event(),r.tenant(),r.outboxState().equals("ACKNOWLEDGED")?"REVIEW":r.outboxState(),r.createdAt());
            }
            for(var r:m.cases()) {
                identifier(r.event());require(risks.contains(List.of(r.tenant(),r.member(),r.run())));
                require(Set.of("PENDING_ASSIGNMENT","ASSIGNED","ACKNOWLEDGED","CLOSED").contains(r.state()) && r.createdAt()>0);
                require(db.queryForObject("select count(*) from care_risk where tenant=? and member_id=? and run_id=? and event_id=?",Integer.class,
                    r.tenant(),r.member(),r.run(),r.event())==1);
                cases.add(List.of(r.tenant(),r.event()));
                db.update("insert into care_case(tenant,case_id,member_id,run_id,campus,department,assignee,state,created_at) values(?,?,?,?,?,?,?,?,?)",
                    r.tenant(),r.event(),r.member(),r.run(),r.campus(),r.department(),r.assignee(),r.state(),r.createdAt());
                String sid=db.queryForObject("select session_id from care_turn where tenant=? and member_id=? and run_id=?",String.class,
                    r.tenant(),r.member(),r.run());
                db.update("insert into care_case_session(tenant,case_id,member_id,session_id) values(?,?,?,?)",r.tenant(),r.event(),r.member(),sid);
                db.update("insert into care_case_event(tenant,event_id,case_id,member_id,run_id) values(?,?,?,?,?)",r.tenant(),r.event(),r.event(),r.member(),r.run());
                db.update("update care_risk set case_state='CREATED' where event_id=?",r.event());
            }
            for(var r:m.notes()) {
                identifier(r.id());identifier(r.actor());require(cases.contains(List.of(r.tenant(),r.event())) && r.text()!=null && r.createdAt()>0);
                db.update("insert into care_note(tenant,case_id,note_id,actor,content_text,created_at) values(?,?,?,?,?,?)",
                    r.tenant(),r.event(),r.id(),r.actor(),r.text(),r.createdAt());
            }
            for(var r:m.feedback()) {
                require(turns.contains(List.of(r.tenant(),r.member(),r.run())) && r.text()!=null);
                db.update("insert into care_feedback(tenant,member_id,run_id,feedback_text) values(?,?,?,?)",r.tenant(),r.member(),r.run(),r.text());
            }
            for(var r:m.audit()) {
                identifier(r.id());identifier(r.tenant());identifier(r.actor());identifier(r.action());identifier(r.resource());
                require(r.createdAt()>0);
                db.update("insert into care_audit(audit_id,tenant,actor,action_name,resource_id,created_at) values(?,?,?,?,?,?)",
                    r.id(),r.tenant(),r.actor(),r.action(),r.resource(),r.createdAt());
            }
            db.update("insert into care_import(batch_id,checksum,imported_at) values(?,?,?)",m.batchId(),checksum,System.currentTimeMillis());
            if(!commit) st.setRollbackOnly();
        });
    }
}
