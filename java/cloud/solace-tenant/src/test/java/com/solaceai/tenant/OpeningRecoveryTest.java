package com.solaceai.tenant;

import com.solaceai.tcc.BranchCommand;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

class OpeningRecoveryTest {
    JdbcTemplate db;
    BranchRouter router;
    OpeningService service;
    @BeforeEach void setup() {
        var ds=new DriverManagerDataSource("jdbc:h2:mem:"+java.util.UUID.randomUUID()+";MODE=MySQL;DB_CLOSE_DELAY=-1","sa","");
        new ResourceDatabasePopulator(new ClassPathResource("db/migration/V1__tenant.sql")).execute(ds);
        db=new JdbcTemplate(ds);
        router=mock(BranchRouter.class);
        service=new OpeningService(db,router,mock(GlobalOpening.class),mock(SeataStatusReader.class));
        db.update("insert into opening(opening_id,tenant_id,account_id,school_code,school_name,xid,state) values('op','school','account','code','School','xid','PREPARED')");
    }
    void branch(String name,long id) {
        db.update("insert into opening_branch values('op',?,'xid',?)",name,id);
    }
    @Test void partialCommitReconcilesBeforeReady() {
        branch("tenant",1); branch("identity",2); branch("knowledge",3);
        db.update("insert into school values('school','op','code','School','PREPARED')");
        var states=new java.util.HashMap<String,String>();
        states.put("tenant","CONFIRMED"); states.put("identity","TRIED"); states.put("knowledge","TRIED");
        when(router.invoke(anyString(),any(BranchCommand.class),eq("xid"),anyLong())).thenAnswer(i->{
            String op=i.getArgument(0); BranchCommand c=i.getArgument(1);
            if (op.equals("status")) return states.get(c.branch());
            if (op.equals("confirm")) { states.put(c.branch(),"CONFIRMED"); return true; }
            return false;
        });
        assertFalse(service.ready("school"));
        assertEquals("READY",service.reconcile("op"));
        assertTrue(service.ready("school"));
        assertEquals(3,states.values().stream().filter("CONFIRMED"::equals).count());
    }
    @Test void abortHandlesIncompleteBranchesAndNeverActivates() {
        db.update("update opening set state='ABORT_REQUESTED'");
        branch("tenant",1);
        when(router.invoke(eq("status"),any(BranchCommand.class),eq("xid"),eq(1L))).thenReturn("ABSENT");
        when(router.invoke(eq("cancel"),any(BranchCommand.class),eq("xid"),eq(1L))).thenReturn(true);
        assertEquals("CANCELLED",service.reconcile("op"));
        assertFalse(service.ready("school"));
    }
    @Test void recoveryRotatesPastStuckFirstHundred() {
        for (int i=0;i<101;i++) db.update("insert into opening(opening_id,tenant_id,account_id,school_code,school_name,state) values(?,?,?,?,?,'CREATED')",
                "id-%03d".formatted(i),"school-"+i,"account","code-"+i,"School");
        var mockService=mock(OpeningService.class);
        var recovery=new OpeningRecovery(db,mockService);
        recovery.recover();
        verify(mockService,never()).recover("id-100");
        recovery.recover();
        verify(mockService).recover("id-100");
        recovery.recover();
        verify(mockService,times(2)).recover("id-000");
    }
    @Test void replayWithChangedPayloadIsRejected() {
        assertThrows(org.springframework.web.server.ResponseStatusException.class,
                ()->service.open(new OpeningRequest("op","school","other","code","School")));
        verifyNoInteractions(router);
    }
}
