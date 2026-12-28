package com.solaceai.framework.governance;

import com.alibaba.nacos.api.NacosFactory;
import com.alibaba.nacos.api.config.ConfigService;
import com.alibaba.nacos.api.config.listener.Listener;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.env.Environment;

import java.util.Properties;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/** Reads one configuration document. This client never registers an instance or publishes config. */
public final class NacosRuleSubscriber implements AutoCloseable {
    private static final Logger LOG = LoggerFactory.getLogger(NacosRuleSubscriber.class);
    private final RuleSnapshot rules;
    private final Environment env;
    private final ScheduledExecutorService worker = Executors.newSingleThreadScheduledExecutor(r -> {
        Thread t = new Thread(r, "sentinel-rule-reader");
        t.setDaemon(true);
        return t;
    });
    private volatile ConfigService client;
    private volatile boolean closed;
    private final Listener listener = new Listener() {
        public java.util.concurrent.Executor getExecutor() { return null; }
        public void receiveConfigInfo(String content) { apply(content); }
    };

    public NacosRuleSubscriber(RuleSnapshot rules, Environment env) {
        this.rules = rules;
        this.env = env;
        if (!env.getProperty("solace.governance.nacos.server-addr", "").isBlank()) {
            worker.scheduleWithFixedDelay(this::connect, 0, 10, TimeUnit.SECONDS);
        }
    }

    private void apply(String content) {
        if (!rules.install(content)) LOG.warn("Rejected or absent Sentinel rule snapshot; retaining current rules");
    }

    private synchronized void connect() {
        if (closed || client != null) return;
        ConfigService candidate = null;
        try {
            Properties p = new Properties();
            p.setProperty("serverAddr", env.getRequiredProperty("solace.governance.nacos.server-addr"));
            copy(p, "namespace", "namespace");
            copy(p, "username", "username");
            copy(p, "password", "password");
            candidate = NacosFactory.createConfigService(p);
            String initial = candidate.getConfigAndSignListener(
                    env.getProperty("solace.governance.nacos.data-id", "sentinel-rules.properties"),
                    env.getProperty("solace.governance.nacos.group", "SOLACE_GOVERNANCE"), 3000, listener);
            apply(initial);
            client = candidate;
        } catch (Exception unavailable) {
            LOG.warn("Sentinel rule source unavailable; retaining current rules");
            if (candidate != null) {
                try { candidate.shutDown(); } catch (Exception ignored) { }
            }
        }
    }

    private void copy(Properties target, String key, String property) {
        String value = env.getProperty("solace.governance.nacos." + property, "");
        if (!value.isBlank()) target.setProperty(key, value);
    }

    @Override public synchronized void close() {
        closed = true;
        worker.shutdownNow();
        if (client != null) {
            try { client.shutDown(); } catch (Exception ignored) { }
        }
    }
}
