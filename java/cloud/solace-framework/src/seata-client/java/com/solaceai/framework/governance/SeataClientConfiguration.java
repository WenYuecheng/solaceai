package com.solaceai.framework.governance;

import org.apache.seata.spring.annotation.GlobalTransactionScanner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Profile;
import org.springframework.core.env.Environment;

@Configuration(proxyBeanMethods = false)
@Profile("seata-client")
public class SeataClientConfiguration {
    @Bean
    public static GlobalTransactionScanner globalTransactionScanner(Environment environment) {
        return new GlobalTransactionScanner(
                environment.getRequiredProperty("solace.seata.application-id"),
                environment.getProperty("solace.seata.tx-group", "solace_tx_group"));
    }
}
