package com.solaceai.tenant;

import org.apache.seata.spring.annotation.GlobalTransactionScanner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration(proxyBeanMethods=false)
public class SeataConfiguration {
    @Bean
    public static GlobalTransactionScanner globalTransactionScanner() {
        return new GlobalTransactionScanner("solace-tenant", "solace_tx_group");
    }
}
