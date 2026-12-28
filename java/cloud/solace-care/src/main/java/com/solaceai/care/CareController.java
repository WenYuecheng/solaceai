package com.solaceai.care;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.bind.annotation.*;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import java.util.*;

@RestController
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareController {
    private final CareIdentity identity;
    private final CareStore store;
    private final CareRecords cases;
    public CareController(CareIdentity identity,CareStore store,CareRecords cases) { this.identity=identity;this.store=store;this.cases=cases; }
    private com.solaceai.api.identity.IdentityContracts.Session student(HttpServletRequest req) {
        var s=identity.verify(req); CareIdentity.student(s);return s;
    }
    private static String text(Map<String,Object> body,String key) {
        if(body==null || !(body.get(key) instanceof String s) || s.isBlank() || s.length()>1000)
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        return s;
    }
    @GetMapping("/api/sessions") public Map<String,Object> sessions(HttpServletRequest req,
            @RequestParam(defaultValue="50") int limit,@RequestParam(defaultValue="0") int offset) {
        var s=student(req);
        if(limit<1 || limit>50 || offset<0) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        var all=store.sessions(s.tenantId(),s.memberId());
        return Map.of("items",all.stream().skip(offset).limit(limit).toList(),"total",all.size(),"limit",limit,"offset",offset);
    }
    @GetMapping("/api/sessions/{id}") public Map<String,Object> detail(HttpServletRequest req,@PathVariable String id) {
        var s=student(req);return Map.of("sessionId",id,"messages",store.messages(s.tenantId(),s.memberId(),id));
    }
    @DeleteMapping("/api/sessions/{id}") public Map<String,Boolean> hide(HttpServletRequest req,@PathVariable String id) {
        var s=student(req);store.hide(s.tenantId(),s.memberId(),id);return Map.of("deleted",true);
    }
    @GetMapping({"/api/memories","/api/profile/memory"}) public List<Map<String,Object>> memories(HttpServletRequest req) {
        var s=student(req);return store.memories(s.tenantId(),s.memberId());
    }
    @PostMapping({"/api/memories","/api/profile/memory"}) public Map<String,Object> remember(HttpServletRequest req,@RequestBody Map<String,Object> body) {
        var s=student(req);return store.remember(s.tenantId(),s.memberId(),text(body,"summary"));
    }
    @PostMapping("/api/reports/{id}/generate") public Map<String,Object> generate(HttpServletRequest req,@PathVariable String id) {
        var s=student(req);return store.generateReport(s.tenantId(),s.memberId(),id);
    }
    @DeleteMapping({"/api/memories/{id}","/api/profile/memory/{id}"}) public Map<String,Boolean> forget(HttpServletRequest req,@PathVariable long id) {
        var s=student(req);store.deleteMemory(s.tenantId(),s.memberId(),id);return Map.of("deleted",true);
    }
    @GetMapping("/api/evidence/{run}/{chunk}") public Map<String,Object> evidence(HttpServletRequest req,@PathVariable String run,@PathVariable String chunk) {
        var s=student(req);return store.evidence(s.tenantId(),s.memberId(),run,chunk);
    }
    @PostMapping("/api/feedback") public Map<String,Object> feedback(HttpServletRequest req,@RequestBody Map<String,Object> body) {
        var s=student(req);String run=text(body,"runId");
        if(!(body.get("helpful") instanceof Boolean)) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
        store.feedback(s.tenantId(),s.memberId(),run,body.toString());return Map.of("saved",true);
    }
    @GetMapping({"/api/reports/me","/api/reports"}) public List<Map<String,Object>> reports(HttpServletRequest req) {
        var s=student(req);return store.reports(s.tenantId(),s.memberId());
    }
    @GetMapping("/api/reports/{id}") public Map<String,Object> report(HttpServletRequest req,@PathVariable String id) {
        return reports(req).stream().filter(r->id.equals(r.get("run_id"))).findFirst().orElseThrow(()->new ResponseStatusException(HttpStatus.NOT_FOUND));
    }
    @GetMapping("/api/profile/export") public List<Map<String,Object>> export(HttpServletRequest req) {
        var s=student(req);return store.export(s.tenantId(),s.memberId());
    }
    @GetMapping("/api/admin/conversations/{session}")
    public List<Map<String,Object>> conversation(HttpServletRequest req,@PathVariable String session) {
        return cases.conversation(identity.verify(req),session,false);
    }
    @GetMapping("/api/admin/conversations/{session}/run-traces")
    public List<Map<String,Object>> conversationTraces(HttpServletRequest req,@PathVariable String session) {
        return cases.conversation(identity.verify(req),session,true);
    }
    @GetMapping("/api/admin/cases") public List<Map<String,Object>> cases(HttpServletRequest req) { return cases.list(identity.verify(req)); }
    @GetMapping("/api/admin/cases/pending") public List<Map<String,Object>> pending(HttpServletRequest req) { return cases.pending(identity.verify(req)); }
    @PostMapping("/api/admin/cases/{id}/assign") public Map<String,Boolean> assign(HttpServletRequest req,@PathVariable String id,@RequestBody Map<String,Object> body) {
        var s=identity.verify(req); var target=identity.member(req,text(body,"memberId"));cases.assign(s,id,target);return Map.of("assigned",true);
    }
    @GetMapping("/api/admin/cases/{id}/notes") public List<Map<String,Object>> notes(HttpServletRequest req,@PathVariable String id) {
        return cases.notes(identity.verify(req),id);
    }
    @PostMapping("/api/admin/cases/{id}/notes") public Map<String,Object> note(HttpServletRequest req,@PathVariable String id,@RequestBody Map<String,Object> body) {
        return cases.apply(identity.verify(req),id,"notes",text(body,"note"));
    }
    @PostMapping("/api/admin/cases/{id}/acknowledge") public Map<String,Object> acknowledge(HttpServletRequest req,@PathVariable String id) {
        return cases.apply(identity.verify(req),id,"acknowledge","");
    }
    @PostMapping("/api/admin/cases/{id}/close") public Map<String,Object> close(HttpServletRequest req,@PathVariable String id,@RequestBody Map<String,Object> body) {
        return cases.apply(identity.verify(req),id,"close",text(body,"reason"));
    }
}
