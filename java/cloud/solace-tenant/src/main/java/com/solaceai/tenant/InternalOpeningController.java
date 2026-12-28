package com.solaceai.tenant;

import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/internal")
public class InternalOpeningController {
    private final OpeningService service;
    private final String secret;
    public InternalOpeningController(OpeningService service,@Value("${SOLACE_INTERNAL_SECRET:}") String secret) {
        this.service=service; this.secret=secret;
    }
    private void check(String supplied) {
        if (!InternalAccess.authorized(secret,supplied)) throw new ResponseStatusException(HttpStatus.FORBIDDEN);
    }
    public record OpeningResult(String openingId,String state) {}
    @PostMapping("/onboard")
    public OpeningResult onboard(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@RequestBody OpeningRequest request) {
        check(supplied);
        try { return new OpeningResult(request.openingId(),service.open(request)); }
        catch (IllegalArgumentException e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST); }
    }
    @PostMapping("/openings/{id}/reconcile")
    public String reconcile(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@PathVariable String id) {
        check(supplied); return service.reconcile(id);
    }
    @GetMapping("/tenants/{id}/ready")
    public boolean ready(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@PathVariable String id) {
        check(supplied); return service.ready(id);
    }
}
