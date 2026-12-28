package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.Input;
import org.springframework.stereotype.Component;
import java.util.*;

/** In-process MCP JSON-RPC dispatch. The host supplies the authenticated scope out of band. */
@Component
public class ScopedMcp {
    private final ScopedTools tools;
    public ScopedMcp(ScopedTools tools) { this.tools=tools; }
    public Map<String,Object> dispatch(Map<String,Object> request,Input scope) {
        Object id=request.get("id");
        if (!"2.0".equals(request.get("jsonrpc")) || !(request.get("method") instanceof String method))
            return error(id,-32600,"Invalid request");
        try {
            Object result;
            switch (method) {
                case "initialize" -> result=Map.of("protocolVersion","2024-11-05","capabilities",Map.of("tools",Map.of()),
                        "serverInfo",Map.of("name","solace-care","version","1"));
                case "ping" -> result=Map.of();
                case "tools/list" -> {
                    List<Map<String,Object>> catalog=new ArrayList<>();
                    for (String name:tools.names()) {
                        catalog.add(Map.of("name",name,"description",name,"inputSchema",ScopedCallback.schema(name)));
                    }
                    result=Map.of("tools",catalog);
                }
                case "tools/call" -> {
                    if (!(request.get("params") instanceof Map<?,?> p) || !(p.get("name") instanceof String name)
                            || !(p.get("arguments") instanceof Map<?,?> raw)) return error(id,-32602,"Invalid parameters");
                    Map<String,Object> args=new HashMap<>();
                    for (var entry:raw.entrySet()) {
                        if (!(entry.getKey() instanceof String key)) return error(id,-32602,"Invalid parameters");
                        args.put(key,entry.getValue());
                    }
                    var value=ScopedCallback.execute(tools,scope,name,args);
                    result=Map.of("content",List.of(Map.of("type","text","text",value.observation())),
                            "structuredContent",value,"isError",false);
                }
                default -> { return error(id,-32601,"Method not found"); }
            }
            Map<String,Object> reply=new LinkedHashMap<>(); reply.put("jsonrpc","2.0"); reply.put("id",id); reply.put("result",result);
            return reply;
        } catch (IllegalArgumentException | SecurityException e) { return error(id,-32602,"Invalid or unauthorized tool"); }
    }
    private Map<String,Object> error(Object id,int code,String message) {
        Map<String,Object> reply=new LinkedHashMap<>(); reply.put("jsonrpc","2.0"); reply.put("id",id);
        reply.put("error",Map.of("code",code,"message",message)); return reply;
    }
    public ScopedTools.ToolResult invoke(String name,Map<String,Object> args,Input scope) {
        var reply=dispatch(Map.of("jsonrpc","2.0","id",1,"method","tools/call",
                "params",Map.of("name",name,"arguments",args)),scope);
        if (reply.get("result") instanceof Map<?,?> r && r.get("structuredContent") instanceof ScopedTools.ToolResult value) return value;
        throw new SecurityException("Tool request rejected");
    }
}
