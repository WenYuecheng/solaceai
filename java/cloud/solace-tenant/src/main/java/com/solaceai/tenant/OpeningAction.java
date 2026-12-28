package com.solaceai.tenant;

import org.apache.seata.rm.tcc.api.*;

@LocalTCC
public interface OpeningAction {
    @TwoPhaseBusinessAction(name="solaceSchoolOpening", commitMethod="commit", rollbackMethod="rollback")
    boolean prepare(BusinessActionContext context, @BusinessActionContextParameter(value="payload",paramName="payload") String payload);
    boolean commit(BusinessActionContext context);
    boolean rollback(BusinessActionContext context);
}
