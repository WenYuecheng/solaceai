package com.solaceai.knowledge;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.ApplicationContext;
import org.springframework.test.context.ActiveProfiles;
import static org.junit.jupiter.api.Assertions.*;

@SpringBootTest(properties={"solace.p3-enabled=true","solace.internal-secret=synthetic-test-secret",
    "spring.datasource.url=jdbc:h2:mem:contextknowledge;MODE=MySQL;DB_CLOSE_DELAY=-1",
    "spring.cloud.config.enabled=false","spring.cloud.consul.enabled=false","spring.cloud.consul.discovery.enabled=false","spring.cloud.consul.discovery.catalog-services-watch.enabled=false"})
@ActiveProfiles("test")
class KnowledgeContextTest {
    @Autowired ApplicationContext context;
    @Test void enabledOnlyInExplicitTestContext() {
        assertNotNull(context.getBean(KnowledgeController.class));
        assertNotNull(context.getBean(KnowledgeStore.class));
        assertNotNull(context.getBean(KnowledgeParticipant.class));
    }
}
