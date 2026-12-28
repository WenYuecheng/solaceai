package com.solaceai.framework.governance;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;
import org.springframework.core.env.MapPropertySource;
import java.util.Map;

import java.net.InetSocketAddress;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfEnvironmentVariable(named = "SOLACE_TEST_SEATA", matches = "true")
class SeataDiscoveryTest {
    @Test void nativeRegistryDiscoversCoordinatorAndClientInitializes() throws Exception {
        Class<?> factory = Class.forName("org.apache.seata.discovery.registry.RegistryFactory");
        Object registry = factory.getMethod("getInstance").invoke(null);
        Class<?> registryType = Class.forName("org.apache.seata.discovery.registry.RegistryService");
        @SuppressWarnings("unchecked")
        List<InetSocketAddress> addresses = (List<InetSocketAddress>) registryType
                .getMethod("lookup", String.class).invoke(registry, "solace_tx_group");
        assertFalse(addresses.isEmpty(), "No Seata coordinator discovered through Nacos");
        String expected = System.getenv("SOLACE_TEST_SEATA_PORT");
        if (expected != null) assertTrue(addresses.stream().anyMatch(a -> a.getPort() == Integer.parseInt(expected)));
        assertTrue(addresses.stream().allMatch(a -> a.getAddress() != null && a.getAddress().isLoopbackAddress()),
                "Integration test only permits loopback coordinators");
        Class<?> scannerType = Class.forName("org.apache.seata.spring.annotation.GlobalTransactionScanner");
        Class<?> config = Class.forName("com.solaceai.framework.governance.SeataClientConfiguration");
        try (var context = new AnnotationConfigApplicationContext()) {
            context.getEnvironment().setActiveProfiles("seata-client");
            context.getEnvironment().getPropertySources().addFirst(new MapPropertySource(
                    "probe", Map.of("solace.seata.application-id", "solace-p1-probe")));
            context.register(config);
            context.refresh();
            Object scanner = context.getBean(scannerType);
            assertEquals("solace_tx_group", scannerType.getMethod("getTxServiceGroup").invoke(scanner));
        }
    }
}
