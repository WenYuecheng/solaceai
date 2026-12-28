package com.solaceai.framework.governance;

import com.alibaba.nacos.api.NacosFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.mock.env.MockEnvironment;

import java.time.Duration;
import java.util.Properties;
import java.util.UUID;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfEnvironmentVariable(named = "SOLACE_TEST_NACOS_ADDR", matches = "127\\.0\\.0\\.1:[0-9]+")
class NacosIntegrationTest {
    @Test void updatesRejectInvalidRetainOnDisconnectAndRollBack() throws Exception {
        String address = System.getenv("SOLACE_TEST_NACOS_ADDR");
        String id = "p1-synthetic-" + UUID.randomUUID() + ".properties";
        String group = "SOLACE_P1_TEST";
        Properties p = new Properties();
        p.setProperty("serverAddr", address);
        var publisher = NacosFactory.createConfigService(p);
        var rules = new RuleSnapshot();
        var env = new MockEnvironment()
                .withProperty("solace.governance.nacos.server-addr", address)
                .withProperty("solace.governance.nacos.data-id", id)
                .withProperty("solace.governance.nacos.group", group);
        String first = "read.qps=11\nmodel.qps=12\nalert.qps=13";
        String second = "read.qps=21\nmodel.qps=22\nalert.qps=23";
        NacosRuleSubscriber subscriber = null;
        try {
            assertTrue(publisher.publishConfig(id, group, first));
            subscriber = new NacosRuleSubscriber(rules, env);
            await(() -> first.equals(rules.current()));
            assertTrue(publisher.publishConfig(id, group, "read.qps=0"));
            Thread.sleep(1500);
            assertEquals(first, rules.current());
            assertTrue(publisher.publishConfig(id, group, second));
            await(() -> second.equals(rules.current()));
            subscriber.close();
            subscriber = null;
            assertTrue(publisher.publishConfig(id, group, first));
            Thread.sleep(500);
            assertEquals(second, rules.current());
            subscriber = new NacosRuleSubscriber(rules, env);
            await(() -> first.equals(rules.current()));
        } finally {
            if (subscriber != null) subscriber.close();
            publisher.removeConfig(id, group);
            publisher.shutDown();
            rules.restoreDefaults();
        }
    }

    @Test void unreachableSourceRetainsLastValidSnapshot() throws Exception {
        var rules = new RuleSnapshot();
        String last = "read.qps=17\nmodel.qps=18\nalert.qps=19";
        assertTrue(rules.install(last));
        var env = new MockEnvironment().withProperty("solace.governance.nacos.server-addr", "127.0.0.1:1");
        try (var subscriber = new NacosRuleSubscriber(rules, env)) {
            Thread.sleep(4000);
            assertEquals(last, rules.current());
        } finally {
            rules.restoreDefaults();
        }
    }

    private static void await(BooleanSupplier condition) throws Exception {
        long deadline = System.nanoTime() + Duration.ofSeconds(25).toNanos();
        while (!condition.getAsBoolean() && System.nanoTime() < deadline) Thread.sleep(100);
        assertTrue(condition.getAsBoolean(), "Timed out waiting for Nacos rule update");
    }
}
