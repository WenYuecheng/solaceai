package com.solaceai.knowledge;

import com.solaceai.api.knowledge.KnowledgeContracts.*;
import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.tcc.InternalAccess;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Profile;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestClient;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.multipart.MultipartFile;
import java.util.*;

@RestController
@Profile({"test","p3"})
@ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class KnowledgeController {
    private final KnowledgeStore store;
    private final DoclingParser parser;
    private final RestClient identity;
    private final String secret,origin;
    public KnowledgeController(KnowledgeStore store,DoclingParser parser,
        @Value("${solace.knowledge.identity-url}") String identityUrl,
        @Value("${solace.internal-secret}") String secret,
        @Value("${solace.knowledge.origin:http://localhost:5173}") String origin) {
        this.store=store;this.parser=parser;this.identity=LocalCompute.client(identityUrl);this.secret=secret;this.origin=origin;
    }
    private void check(boolean ok) { if(!ok) throw new ResponseStatusException(HttpStatus.FORBIDDEN); }
    private String admin(String cookie,String tenant) { return verified(cookie,tenant,true); }
    private String verified(String cookie,String tenant,boolean requireAdmin) {
        check(cookie!=null && tenant!=null && !tenant.isBlank() && secret!=null && !secret.isBlank());
        Session session;
        try {
            session=identity.post().uri("/internal/session/verify")
                .header(InternalAccess.SECRET_HEADER,secret).header("X-Scope-Expected-Tenant",tenant)
                .body(Map.of("token",cookie)).retrieve().body(Session.class);
        } catch(RuntimeException e) { throw new ResponseStatusException(HttpStatus.FORBIDDEN); }
        check(session!=null && tenant.equals(session.tenantId()) && session.memberId()!=null && session.roles()!=null
            && (!requireAdmin || session.roles().stream().anyMatch(g->"SCHOOL_ADMIN".equals(g.role()) && g.campusId()==null && g.departmentId()==null)));
        return session.tenantId();
    }
    private void mutation(String supplied) { check(origin.equals(supplied)); }
    private String sign(KnowledgeStore.Backup backup) {
        try {
            var mac=javax.crypto.Mac.getInstance("HmacSHA256");
            mac.init(new javax.crypto.spec.SecretKeySpec(secret.getBytes(java.nio.charset.StandardCharsets.UTF_8),"HmacSHA256"));
            return HexFormat.of().formatHex(mac.doFinal(("knowledge-backup:" + KnowledgeStore.canonical(backup))
                .getBytes(java.nio.charset.StandardCharsets.UTF_8)));
        } catch(java.security.GeneralSecurityException e) { throw new IllegalStateException(e); }
    }
    @GetMapping("/api/v2/knowledge/status")
    public Map<String,Object> status(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant) {
        return store.status(admin(cookie,tenant));
    }
    @PostMapping("/api/v2/knowledge/backup")
    public KnowledgeStore.Backup backup(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin) {
        mutation(origin);
        var b=store.backup(admin(cookie,tenant));
        return new KnowledgeStore.Backup(b.format(),b.tenantId(),b.documents(),sign(b));
    }
    @PostMapping("/api/v2/knowledge/restore")
    public Map<String,Object> restore(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@RequestBody KnowledgeStore.Backup backup) {
        mutation(origin);String t=admin(cookie,tenant);
        check(backup!=null && t.equals(backup.tenantId()) && backup.documents()!=null
            && backup.documents().size()<=1000 && backup.signature()!=null);
        check(backup.documents().stream().allMatch(d->d!=null && d.documentId()!=null && d.documentId().length()<=100
            && d.source()!=null && d.source().length()<=240 && d.content()!=null && d.content().length()<=1_000_000
            && d.digest()!=null && d.digest().length()==64)
            && backup.documents().stream().mapToLong(d->d.content().length()).sum()<=20_000_000
            && backup.format()!=null && backup.format().length()<=100 && backup.signature().length()==64);
        String expected=sign(backup);
        check(java.security.MessageDigest.isEqual(expected.getBytes(java.nio.charset.StandardCharsets.US_ASCII),
            backup.signature().getBytes(java.nio.charset.StandardCharsets.US_ASCII)));
        return store.restore(t,backup);
    }
    @PostMapping("/api/v2/knowledge/versions/{id}/cleanup")
    public Map<String,Integer> cleanup(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@PathVariable String id) {
        mutation(origin);return Map.of("chunks",store.cleanup(admin(cookie,tenant),id));
    }
    @PostMapping("/internal/knowledge/search")
    public SearchResult search(@RequestHeader(name=InternalAccess.SECRET_HEADER,required=false) String supplied,@RequestBody Search request) {
        check(InternalAccess.authorized(secret,supplied));
        return store.internalSearch(request);
    }
    @PostMapping("/api/v2/knowledge/search")
    public SearchResult searchUser(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,@RequestBody Search request) {
        // Management search exposes candidate diagnostics and requires school-wide administration.
        String t=verified(cookie,tenant,false);
        return store.search(new Search(t,request.query(),request.topK()),false);
    }
    @PostMapping("/api/v2/knowledge")
    public Version ingest(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@RequestBody Ingest body) {
        mutation(origin);return store.ingest(admin(cookie,tenant),body);
    }
    @PostMapping("/api/v2/knowledge/file")
    public Version file(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@RequestPart("file") MultipartFile file,
        @RequestParam(name="document_id",required=false) String doc) throws java.io.IOException {
        mutation(origin);String t=admin(cookie,tenant);
        String source=file.getOriginalFilename();String content=parser.parse(source,file.getBytes());
        return store.ingest(t,new Ingest(doc,source,content));
    }
    @PostMapping("/api/v2/knowledge/preview")
    public Map<String,Object> preview(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@RequestPart("file") MultipartFile file) throws java.io.IOException {
        mutation(origin);admin(cookie,tenant);String text=parser.parse(file.getOriginalFilename(),file.getBytes());
        String source=file.getOriginalFilename();
        String parserName=source.toLowerCase(Locale.ROOT).matches(".*\\.(txt|md)")?"text":"docling";
        return Map.of("source",source,"markdown",text,"parser",parserName,"content_hash",KnowledgeStore.digest(text));
    }
    @GetMapping("/api/v2/knowledge/documents")
    public List<Map<String,Object>> documents(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant) {
        return store.documents(admin(cookie,tenant));
    }
    @GetMapping("/api/v2/knowledge/document-content")
    public Map<String,Object> content(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestParam("document_id") String doc,@RequestParam(defaultValue="0") int offset) {
        String t=admin(cookie,tenant);
        var rows=store.content(t,doc,offset);
        return Map.of("total",store.contentCount(t,doc),"chunks",rows);
    }
    @PostMapping("/api/v2/knowledge/versions/{id}/retry")
    public Version retry(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@PathVariable String id) {
        mutation(origin);return store.retry(admin(cookie,tenant),id);
    }
    @PostMapping("/api/v2/knowledge/versions/{id}/rollback")
    public void rollback(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@PathVariable String id) {
        mutation(origin);store.rollback(admin(cookie,tenant),id);
    }
    @PostMapping("/api/v2/knowledge/rebuild-vector")
    public Map<String,Integer> rebuild(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin) {
        mutation(origin);return Map.of("indexedChunks",store.rebuild(admin(cookie,tenant)));
    }
    @PostMapping("/api/v2/knowledge/versions/{id}/activate")
    public Version activate(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@PathVariable String id) {
        mutation(origin);return store.activate(admin(cookie,tenant),id);
    }
    @DeleteMapping("/api/v2/knowledge/documents")
    public Map<String,Integer> delete(@CookieValue(name="solace_scope",required=false) String cookie,
        @RequestHeader(name="X-Scope-Expected-Tenant",required=false) String tenant,
        @RequestHeader(name="Origin",required=false) String origin,@RequestParam("document_id") String doc) {
        mutation(origin);return Map.of("deletedChunks",store.delete(admin(cookie,tenant),doc));
    }
}
