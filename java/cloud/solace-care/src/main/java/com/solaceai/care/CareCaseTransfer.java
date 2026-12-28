package com.solaceai.care;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.bind.annotation.*;
import java.util.*;

@RestController
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("${solace.p3-enabled:false} and ${solace.p4-enabled:false}")
public class CareCaseTransfer {
    private final CareIdentity identity;
    private final CareRecords records;
    public CareCaseTransfer(CareIdentity identity,CareRecords records) { this.identity=identity;this.records=records; }
    @GetMapping("/api/admin/cases/managed")
    public List<Map<String,Object>> managed(HttpServletRequest request) {
        return records.managed(identity.verify(request));
    }
    public record Transfer(String memberId,String reason) {}
    @PostMapping("/api/admin/cases/{id}/transfer")
    public Map<String,Boolean> transfer(HttpServletRequest request,@PathVariable String id,@RequestBody Transfer body) {
        var session=identity.verify(request);
        if(body==null || body.memberId()==null) throw new org.springframework.web.server.ResponseStatusException(org.springframework.http.HttpStatus.BAD_REQUEST);
        var member=identity.member(request,body.memberId());
        records.transfer(session,id,member,body.reason());
        return Map.of("transferred",true);
    }
    @PostMapping("/api/admin/cases/{id}/handoff")
    public Map<String,Object> handoff(HttpServletRequest request,@PathVariable String id) {
        return records.handoff(identity.verify(request),id);
    }
}
