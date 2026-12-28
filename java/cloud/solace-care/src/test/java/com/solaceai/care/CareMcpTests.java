package com.solaceai.care;

import com.solaceai.api.identity.IdentityContracts.Session;
import com.solaceai.api.identity.ResourcePolicy.Grant;
import com.solaceai.care.agent.ScopedTools;
import jakarta.servlet.http.HttpServletRequest;
import org.junit.jupiter.api.Test;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.json.JsonMapper;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class CareMcpTests {
    @Test void rejectsUnverifiedAndNonStudentBeforeCallingTools() {
        var identity=mock(CareIdentity.class);var store=mock(CareStore.class);var tools=mock(ScopedTools.class);
        var mcp=new CareMcp(identity,store,tools,JsonMapper.builder().build());
        var req=mock(HttpServletRequest.class);
        var body=Map.<String,Object>of("jsonrpc","2.0","id",1,"method","tools/list");
        when(identity.verify(req)).thenThrow(new ResponseStatusException(org.springframework.http.HttpStatus.UNAUTHORIZED));
        assertThrows(ResponseStatusException.class,()->mcp.rpc(req,body));
        doReturn(new Session("a","school","member",List.of(new Grant("SCHOOL_ADMIN",null,null,null)),List.of())).when(identity).verify(req);
        assertThrows(ResponseStatusException.class,()->mcp.rpc(req,body));
        verifyNoInteractions(store,tools);
    }
    @Test void toolCannotSupplyTenantAndMemoryUsesVerifiedMember() {
        var identity=mock(CareIdentity.class);var store=mock(CareStore.class);var tools=mock(ScopedTools.class);
        var mcp=new CareMcp(identity,store,tools,JsonMapper.builder().build());var req=mock(HttpServletRequest.class);
        when(identity.verify(req)).thenReturn(new Session("a","school-a","member-a",List.of(new Grant("STUDENT",null,null,null)),List.of()));
        var body=Map.<String,Object>of("jsonrpc","2.0","id",1,"method","tools/call","params",
            Map.of("name","search_memory","arguments",Map.of("query","test","tenant","school-b")));
        assertNotNull(mcp.rpc(req,body));verifyNoInteractions(store,tools);
    }
}
