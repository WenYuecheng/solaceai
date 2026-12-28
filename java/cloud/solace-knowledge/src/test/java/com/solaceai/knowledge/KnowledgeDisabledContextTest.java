package com.solaceai.knowledge;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.ApplicationContext;
import org.springframework.test.context.ActiveProfiles;
import static org.junit.jupiter.api.Assertions.*;

@SpringBootTest(properties={"solace.p3-enabled=false","solace.internal-secret=synthetic-test-secret",
    "spring.datasource.url=jdbc:h2:mem:disabledknowledge;MODE=MySQL;DB_CLOSE_DELAY=-1",
    "spring.cloud.config.enabled=false","spring.cloud.consul.enabled=false"})
@ActiveProfiles("test")
class KnowledgeDisabledContextTest {
    @Autowired ApplicationContext context;
    @Test void businessRoutesDisabledByDefault() {
        assertTrue(context.getBeansOfType(KnowledgeController.class).isEmpty());
        assertNotNull(context.getBean(KnowledgeParticipant.class));
    }
}
