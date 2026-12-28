package com.solaceai.gateway;

import org.springframework.cloud.gateway.config.HttpClientCustomizer;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class GatewayTransport {
    @Bean
    HttpClientCustomizer noAutomaticReplay() {
        return client -> client.disableRetry(true);
    }
}
