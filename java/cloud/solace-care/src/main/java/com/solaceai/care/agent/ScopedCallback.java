package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.Input;
import io.modelcontextprotocol.common.McpTransportContext;
import io.modelcontextprotocol.spec.McpSchema;
import org.springframework.ai.mcp.McpToolUtils;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.util.MimeTypeUtils;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;

/** New callback for each invocation. Only the server can bind the verified principal. */
public final class ScopedCallback implements ToolCallback {
    private static final JsonMapper JSON=JsonMapper.builder().build();
    private final ScopedTools tools;
    private final Input scope;
    private final ToolDefinition definition;

    private ScopedCallback(ScopedTools tools, Input scope, String name) {
        if (!tools.names().contains(name)) throw new IllegalArgumentException("Unknown tool");
        this.tools=tools;
        this.scope=scope;
        definition=ToolDefinition.builder().name(name).description(name)
                .inputSchema(JSON.writeValueAsString(schema(name))).build();
    }

    static Map<String,Object> schema(String name) {
        String field=name.equals("hospital_search") ? "city" : "query";
        return Map.of("type","object","properties",Map.of(field,Map.of("type","string")),
                "required",List.of(field),"additionalProperties",false);
    }

    @Override public ToolDefinition getToolDefinition() { return definition; }

    @Override public String call(String arguments) {
        Map<String,Object> values=JSON.readValue(arguments,new tools.jackson.core.type.TypeReference<>() {});
        return JSON.writeValueAsString(tools.call(definition.name(),values,scope));
    }

    public static ScopedTools.ToolResult execute(ScopedTools tools, Input scope,String name,Map<String,Object> args) {
        var spec=McpToolUtils.toStatelessSyncToolSpecification(new ScopedCallback(tools,scope,name),MimeTypeUtils.APPLICATION_JSON);
        var result=spec.callHandler().apply(McpTransportContext.EMPTY,new McpSchema.CallToolRequest(name,args));
        if (Boolean.TRUE.equals(result.isError()) || result.content().size()!=1
                || !(result.content().getFirst() instanceof McpSchema.TextContent text))
            throw new IllegalArgumentException("MCP tool rejected");
        return JSON.readValue(text.text(),ScopedTools.ToolResult.class);
    }
}
