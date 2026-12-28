package com.solaceai.gateway;

import com.solaceai.api.legacy.LegacyHealthClient;
import com.solaceai.framework.governance.GovernanceConfiguration;
import com.solaceai.framework.governance.IngressCorrelationConfiguration;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.cloud.openfeign.EnableFeignClients;
import org.springframework.context.annotation.Import;

@SpringBootApplication
@EnableFeignClients(clients = LegacyHealthClient.class)
@Import({GovernanceConfiguration.class, IngressCorrelationConfiguration.class})
public class GatewayApplication {
    public static void main(String[] args) {
        SpringApplication.run(GatewayApplication.class, args);
    }
}
