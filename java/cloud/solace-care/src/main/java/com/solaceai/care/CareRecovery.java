package com.solaceai.care;

import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;
import org.springframework.beans.factory.annotation.Value;

@Component
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name="solace.p3-enabled",havingValue="true")
public class CareRecovery {
    private final CareStore store;
    private final boolean enabled;
    public CareRecovery(CareStore store,@Value("${solace.p3-enabled:false}") boolean enabled) { this.store=store;this.enabled=enabled; }
    @Scheduled(fixedDelay=30000)
    public void recover() { if(enabled) { store.recoverCases(); store.reviewInterrupted(); } }
}
