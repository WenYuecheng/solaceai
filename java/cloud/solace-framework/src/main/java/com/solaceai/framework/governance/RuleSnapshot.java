package com.solaceai.framework.governance;

import com.alibaba.csp.sentinel.slots.block.flow.FlowRule;
import com.alibaba.csp.sentinel.slots.block.flow.FlowRuleManager;
import com.alibaba.csp.sentinel.slots.block.RuleConstant;

import java.io.IOException;
import java.io.StringReader;
import java.util.List;
import java.util.Properties;
import java.util.Set;

/** Complete snapshots only. Invalid updates leave the installed rules untouched. */
public final class RuleSnapshot {
    private static final Set<String> KEYS = Set.of("read.qps", "model.qps", "alert.qps");
    private static final String DEFAULTS = "read.qps=100\nmodel.qps=8\nalert.qps=30\n";
    private String current;

    public RuleSnapshot() {
        install(DEFAULTS);
    }

    public synchronized boolean install(String content) {
        if (content == null || content.isBlank()) return false;
        try {
            Properties p = new Properties();
            p.load(new StringReader(content));
            if (!p.stringPropertyNames().equals(KEYS)) return false;
            var rules = List.of(rule(SentinelResources.READ, p.getProperty("read.qps")),
                    rule(SentinelResources.MODEL, p.getProperty("model.qps")),
                    rule(SentinelResources.ALERT, p.getProperty("alert.qps")));
            FlowRuleManager.loadRules(rules);
            current = content;
            return true;
        } catch (IOException | IllegalArgumentException invalid) {
            return false;
        }
    }

    public synchronized String current() { return current; }

    public synchronized void restoreDefaults() { install(DEFAULTS); }

    private static FlowRule rule(String resource, String value) {
        double qps = Double.parseDouble(value.trim());
        if (!Double.isFinite(qps) || qps <= 0 || qps > 100000) {
            throw new IllegalArgumentException("Invalid QPS");
        }
        return new FlowRule(resource).setGrade(RuleConstant.FLOW_GRADE_QPS).setCount(qps);
    }
}
