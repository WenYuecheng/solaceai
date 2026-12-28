package com.solaceai.care;

import com.solaceai.care.agent.ScopedTools;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import tools.jackson.databind.ObjectMapper;
import java.util.*;

/** Stateless JSON-RPC MCP endpoint. All tool scopes are derived from the verified session. */
@RestController
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareMcp {
    private final CareIdentity identity;
    private final CareStore store;
    private final ScopedTools tools;
    private final ObjectMapper json;
    public CareMcp(CareIdentity identity,CareStore store,ScopedTools tools,ObjectMapper json) {
        this.identity=identity;this.store=store;this.tools=tools;this.json=json;
    }
    private Map<String,Object> result(Object id,Object value) {
        var r=new LinkedHashMap<String,Object>();r.put("jsonrpc","2.0");r.put("id",id);r.put("result",value);return r;
    }
    private Map<String,Object> error(Object id,int code,String message) {
        var r=new LinkedHashMap<String,Object>();r.put("jsonrpc","2.0");r.put("id",id);
        r.put("error",Map.of("code",code,"message",message));return r;
    }
    @PostMapping("/api/mcp")
    public ResponseEntity<?> rpc(HttpServletRequest req,@RequestBody Map<String,Object> body) {
        var session=identity.verify(req);CareIdentity.student(session);
        Object id=body.get("id");
        if(!"2.0".equals(body.get("jsonrpc")) || !(body.get("method") instanceof String method)
                || (id!=null && !(id instanceof String || id instanceof Number)))
            return ResponseEntity.ok(error(null,-32600,"Invalid request"));
        if(method.equals("notifications/initialized") && id==null) return ResponseEntity.accepted().build();
        if(id==null) return ResponseEntity.accepted().build();
        if(method.equals("initialize")) return ResponseEntity.ok(result(id,Map.of(
            "protocolVersion","2025-03-26","capabilities",Map.of("tools",Map.of()),
            "serverInfo",Map.of("name","solace-care","version","0.1.0"))));
        if(method.equals("ping")) return ResponseEntity.ok(result(id,Map.of()));
        if(method.equals("tools/list")) {
            var schema=Map.of("type","object","properties",Map.of("query",Map.of("type","string","minLength",1,"maxLength",500)),
                    "required",List.of("query"),"additionalProperties",false);
            var list=List.of(Map.of("name","search_knowledge","description","检索本校授权知识","inputSchema",schema),
                Map.of("name","search_memory","description","读取本人显式记忆","inputSchema",schema));
            return ResponseEntity.ok(result(id,Map.of("tools",list)));
        }
        if(!method.equals("tools/call")) return ResponseEntity.ok(error(id,-32601,"Method not found"));
        if(!(body.get("params") instanceof Map<?,?> params) || !(params.get("name") instanceof String name)
            || !Set.of("search_knowledge","search_memory").contains(name) || !(params.get("arguments") instanceof Map<?,?> args)
            || args.size()!=1 || !(args.get("query") instanceof String query) || query.isBlank() || query.length()>500)
            return ResponseEntity.ok(error(id,-32602,"Invalid params"));
        String memory=store.memories(session.tenantId(),session.memberId()).stream()
            .map(r->Objects.toString(r.get("content"),"")).reduce("",(a,b)->a+"\n"+b);
        var input=new AgentPort.Input(session.tenantId(),session.memberId(),"mcp","mcp",query,"local",false,memory,"",List.of());
        try {
            var value=com.solaceai.care.agent.ScopedCallback.execute(tools,input,name,Map.of("query",query));
            return ResponseEntity.ok(result(id,Map.of("content",List.of(Map.of("type","text","text",json.writeValueAsString(value))),"isError",false)));
        } catch(RuntimeException e) {
            return ResponseEntity.ok(result(id,Map.of("content",List.of(Map.of("type","text","text","Tool unavailable")),"isError",true)));
        }
    }
}
