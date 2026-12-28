package com.solaceai.framework.governance;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.env.Environment;

@Configuration(proxyBeanMethods = false)
public class GovernanceConfiguration {
    @Bean public RuleSnapshot sentinelRuleSnapshot() { return new RuleSnapshot(); }
    @Bean(destroyMethod = "close")
    public NacosRuleSubscriber sentinelRuleSubscriber(RuleSnapshot rules, Environment env) {
        return new NacosRuleSubscriber(rules, env);
    }
}
