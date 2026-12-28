package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.api.identity.ResourcePolicy;
import com.solaceai.api.identity.ResourcePolicy.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;

@Service
public class CareRecords {
    private final JdbcTemplate db;
    private final CareStore store;
    private final TransactionTemplate tx;
    private final boolean p4;
    @org.springframework.beans.factory.annotation.Autowired
    public CareRecords(JdbcTemplate db,CareStore store,PlatformTransactionManager manager,
            @org.springframework.beans.factory.annotation.Value("${solace.p3-enabled:false}") boolean p3,
            @org.springframework.beans.factory.annotation.Value("${solace.p4-enabled:false}") boolean p4) {
        this.db=db;this.store=store;this.tx=new TransactionTemplate(manager);this.p4=p3 && p4;
    }
    CareRecords(JdbcTemplate db,CareStore store,PlatformTransactionManager manager) {
        this(db,store,manager,true,true);
    }
    private static ResponseStatusException missing() { return new ResponseStatusException(HttpStatus.NOT_FOUND); }
    private Resource resource(Map<String,Object> row) {
        return new Resource((String)row.get("tenant"),(String)row.get("campus"),(String)row.get("department"),(String)row.get("assignee"));
    }
    private Map<String,Object> assignment(Map<String,Object> row) {
        if(!p4) return Map.of();
        var found=db.queryForList("select * from care_case_assignment where tenant=? and case_id=?",row.get("tenant"),row.get("case_id"));
        return found.isEmpty()?Map.of():found.getFirst();
    }
    private boolean counselor(Session s,Map<String,Object> row) {
        var a=assignment(row);
        if(!a.isEmpty() && !"COUNSELOR".equals(a.get("role_name"))) return false;
        return s.roles().stream().anyMatch(g->ResourcePolicy.canReadCase(s.tenantId(),s.memberId(),g,resource(row)));
    }
    private boolean advisor(Session s,Map<String,Object> row) {
        if(!p4 || !"ADVISOR".equals(assignment(row).get("role_name"))) return false;
        return s.roles().stream().anyMatch(g->ResourcePolicy.canReadAssignment(s.tenantId(),s.memberId(),g,resource(row)));
    }
    private boolean visible(Session s,Map<String,Object> row) { return counselor(s,row) || advisor(s,row); }
    private boolean manager(Session s,Map<String,Object> row) {
        return s.roles().stream().anyMatch(g->ResourcePolicy.canManageMembers(s.tenantId(),g,resource(row)));
    }
    private Map<String,Object> find(Session s,String id,boolean lock) {
        var list=db.queryForList("select * from care_case where tenant=? and case_id=?"+(lock?" for update":""),s.tenantId(),id);
        if(list.isEmpty()) throw missing();
        return list.getFirst();
    }
    public List<Map<String,Object>> list(Session s) {
        return db.queryForList("select * from care_case where tenant=? order by created_at desc",s.tenantId()).stream()
            .filter(r->visible(s,r)).map(r->{
                var item=new LinkedHashMap<String,Object>();
                item.put("id",r.get("case_id"));item.put("status",r.get("state"));item.put("createdAt",r.get("created_at"));
                String id=(String)r.get("case_id");
                var sessions=db.queryForList("select session_id from care_case_session where tenant=? and case_id=?",s.tenantId(),id);
                if(sessions.isEmpty()) sessions=db.queryForList("select session_id from care_turn where tenant=? and member_id=? and run_id=?",
                    s.tenantId(),r.get("member_id"),r.get("run_id"));
                if(counselor(s,r) && !sessions.isEmpty()) item.put("sessionId",sessions.getFirst().get("session_id"));
                if(counselor(s,r)) item.put("runIds",db.queryForList("select run_id from care_case_event where tenant=? and case_id=? order by run_id",String.class,s.tenantId(),id));
                if(counselor(s,r) && ((List<?>)item.get("runIds")).isEmpty()) item.put("runIds",List.of(r.get("run_id")));
                return (Map<String,Object>)item;
            }).toList();
    }
    public List<Map<String,Object>> pending(Session s) {
        return db.queryForList("select * from care_case where tenant=? and state='PENDING_ASSIGNMENT'",s.tenantId()).stream()
            .filter(r->manager(s,r)).map(r->Map.<String,Object>of("id",r.get("case_id"),"status",r.get("state"))).toList();
    }
    public List<Map<String,Object>> managed(Session s) {
        if(!p4) throw missing();
        return db.queryForList("select * from care_case where tenant=? and state<>'CLOSED' order by created_at desc",s.tenantId()).stream()
            .filter(r->manager(s,r)).map(r->Map.<String,Object>of("id",r.get("case_id"),"status",r.get("state"))).toList();
    }
    private String targetRole(Session s,Map<String,Object> row,com.solaceai.api.identity.IdentityContracts.Member target) {
        var r=resource(row);
        if((target.campusId()!=null && !Objects.equals(target.campusId(),r.campusId()))
            || (target.departmentId()!=null && !Objects.equals(target.departmentId(),r.departmentId())))
            throw new ResponseStatusException(HttpStatus.FORBIDDEN);
        return target.roles().stream().filter(g->("COUNSELOR".equals(g.role()) || (p4 && "ADVISOR".equals(g.role())))
                && target.memberId().equals(g.assigneeId()) && ResourcePolicy.inScope(s.tenantId(),g,r))
            .map(Grant::role).sorted(Comparator.comparingInt(role->"COUNSELOR".equals(role)?0:1))
            .findFirst().orElseThrow(()->new ResponseStatusException(HttpStatus.FORBIDDEN));
    }
    private void setAssignment(Session s,String id,String member,String role) {
        db.update("update care_case set assignee=?,state='ASSIGNED' where tenant=? and case_id=?",member,s.tenantId(),id);
        if(p4) {
            db.update("delete from care_case_assignment where tenant=? and case_id=?",s.tenantId(),id);
            db.update("insert into care_case_assignment(tenant,case_id,member_id,role_name,assignment_id) values(?,?,?,?,?)",
                s.tenantId(),id,member,role,CareStore.id());
        }
    }
    /** Target must be verified through identity before entering this method. */
    public void assign(Session s,String id,com.solaceai.api.identity.IdentityContracts.Member target) {
        tx.executeWithoutResult(st->{
            var row=find(s,id,true);
            if(!manager(s,row)) throw missing();
            String role=targetRole(s,row,target);
            if("CLOSED".equals(row.get("state"))) throw new ResponseStatusException(HttpStatus.CONFLICT);
            if(p4 && target.memberId().equals(row.get("assignee"))) return;
            if(!"PENDING_ASSIGNMENT".equals(row.get("state"))) throw new ResponseStatusException(HttpStatus.CONFLICT);
            setAssignment(s,id,target.memberId(),role);
            store.audit(s.tenantId(),s.memberId(),"CASE_ASSIGNED",id);
        });
    }
    public void transfer(Session s,String id,com.solaceai.api.identity.IdentityContracts.Member target,String reference) {
        if(!p4) throw missing();
        if(reference==null || !reference.matches("REF-[A-Z0-9_-]{1,48}")) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        tx.executeWithoutResult(st->{
            var row=find(s,id,true);
            if(!manager(s,row)) throw missing();
            String role=targetRole(s,row,target);
            if(!Set.of("ASSIGNED","ACKNOWLEDGED").contains(row.get("state"))) throw new ResponseStatusException(HttpStatus.CONFLICT);
            if(target.memberId().equals(row.get("assignee"))) {
                var current=assignment(row);
                if(current.isEmpty() || role.equals(current.get("role_name"))) return;
            }
            setAssignment(s,id,target.memberId(),role);
            db.update("insert into care_case_transfer(tenant,transfer_id,case_id,actor,reference_id,created_at) values(?,?,?,?,?,?)",
                s.tenantId(),CareStore.id(),id,s.memberId(),reference,System.currentTimeMillis());
            store.audit(s.tenantId(),s.memberId(),"CASE_TRANSFERRED",id);
        });
    }
    public Map<String,Object> handoff(Session s,String id) {
        if(!p4) throw missing();
        return tx.execute(st->{
            var row=find(s,id,true);
            if(!advisor(s,row)) throw missing();
            if(!"ACKNOWLEDGED".equals(row.get("state"))) throw new ResponseStatusException(HttpStatus.CONFLICT);
            var assignment=assignment(row);
            var contacts=db.queryForList("select contact_id from care_contact where tenant=? and case_id=? and actor=? and assignment_id=?",
                s.tenantId(),id,s.memberId(),assignment.get("assignment_id"));
            if(contacts.isEmpty()) throw new ResponseStatusException(HttpStatus.CONFLICT);
            db.update("update care_case set assignee=null,state='PENDING_ASSIGNMENT' where tenant=? and case_id=?",s.tenantId(),id);
            db.update("delete from care_case_assignment where tenant=? and case_id=?",s.tenantId(),id);
            store.audit(s.tenantId(),s.memberId(),"CASE_HANDED_OFF",id);
            return Map.of("id",id,"status","PENDING_ASSIGNMENT");
        });
    }
    public List<Map<String,Object>> notes(Session s,String id) {
        var row=find(s,id,false);
        if(!visible(s,row)) throw missing();
        if(advisor(s,row) && !counselor(s,row))
            return db.queryForList("select contact_id,content_text,created_at from care_contact where tenant=? and case_id=? and actor=? and assignment_id=? order by created_at",
                s.tenantId(),id,s.memberId(),assignment(row).get("assignment_id"));
        return db.queryForList("select note_id,content_text,created_at from care_note where tenant=? and case_id=? order by created_at",s.tenantId(),id);
    }
    // A session URL is never sufficient authority to access the student's full history.
    public List<Map<String,Object>> conversation(Session s,String session,boolean traces) {
        return tx.execute(st->{
            var ids=db.queryForList("""
                    select c.case_id from care_case c join care_case_session x
                      on x.tenant=c.tenant and x.case_id=c.case_id and x.member_id=c.member_id
                    where c.tenant=? and x.session_id=? and c.assignee=? and c.state='ACKNOWLEDGED'
                    """,String.class,s.tenantId(),session,s.memberId());
            if(ids.size()!=1) throw missing();
            String id=ids.getFirst();
            var row=find(s,id,true);
            if(!"ACKNOWLEDGED".equals(row.get("state")) || !counselor(s,row)) throw missing();
            String projection=traces ? "t.trace_id,t.created_at" : "e.run_id,t.created_at";
            var data=db.queryForList("select "+projection+"""
                     from care_case_event e join care_run_trace t
                       on t.tenant=e.tenant and t.member_id=e.member_id and t.run_id=e.run_id
                     where e.tenant=? and e.member_id=? and e.case_id=? and t.session_id=?
                     order by t.created_at,t.trace_id
                    """,s.tenantId(),row.get("member_id"),id,session);
            if(data.isEmpty()) throw missing();
            store.audit(s.tenantId(),s.memberId(),traces?"CASE_TRACES":"CASE_CONVERSATION",id);
            return data;
        });
    }
    public Map<String,Object> apply(Session s,String id,String action,String text) {
        return tx.execute(st->{
            var row=find(s,id,true);
            if(!visible(s,row)) throw missing();
            String state=(String)row.get("state");
            if(action.equals("acknowledge")) {
                if(!state.equals("ASSIGNED")) throw new ResponseStatusException(HttpStatus.CONFLICT);
                state="ACKNOWLEDGED";
            } else if(action.equals("close")) {
                if(!counselor(s,row)) throw missing();
                if(!state.equals("ACKNOWLEDGED")) throw new ResponseStatusException(HttpStatus.CONFLICT);
                state="CLOSED";
            } else if(!action.equals("notes") || !state.equals("ACKNOWLEDGED")) throw new ResponseStatusException(HttpStatus.CONFLICT);
            if(text!=null && !text.isBlank()) {
                if(advisor(s,row) && !counselor(s,row))
                    db.update("insert into care_contact(tenant,case_id,contact_id,actor,assignment_id,content_text,created_at) values(?,?,?,?,?,?,?)",
                        s.tenantId(),id,CareStore.id(),s.memberId(),assignment(row).get("assignment_id"),text,System.currentTimeMillis());
                else db.update("insert into care_note(tenant,case_id,note_id,actor,content_text,created_at) values(?,?,?,?,?,?)",
                    s.tenantId(),id,CareStore.id(),s.memberId(),text,System.currentTimeMillis());
            }
            db.update("update care_case set state=? where tenant=? and case_id=?",state,s.tenantId(),id);
            store.audit(s.tenantId(),s.memberId(),"CASE_"+action.toUpperCase(Locale.ROOT),id);
            return Map.of("id",id,"status",state);
        });
    }
}
