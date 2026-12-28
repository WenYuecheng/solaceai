package com.solaceai.gateway;

import java.util.Arrays;
import java.util.List;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.Ordered;
import org.springframework.core.annotation.Order;
import org.springframework.web.cors.CorsConfiguration;
import org.springframework.web.cors.reactive.CorsWebFilter;
import org.springframework.web.cors.reactive.UrlBasedCorsConfigurationSource;

@Configuration
public class GatewayCors {
    @Bean
    @Order(Ordered.HIGHEST_PRECEDENCE)
    CorsWebFilter cors(@Value("${solace.gateway.allowed-origins}") String origins, GatewayRoutePolicy policy) {
        CorsConfiguration config = new CorsConfiguration();
        config.setAllowedOrigins(Arrays.stream(origins.split(",")).map(String::trim).filter(s -> !s.isEmpty()).toList());
        if (config.getAllowedOrigins().contains("*")) {
            throw new IllegalArgumentException("Wildcard origins are not allowed");
        }
        config.setAllowCredentials(true);
        config.setAllowedMethods(policy.legacyMode() ? List.of("GET", "HEAD", "OPTIONS")
                : List.of("GET", "HEAD", "OPTIONS", "POST", "PUT", "DELETE"));
        config.setAllowedHeaders(policy.legacyMode()
                ? List.of("Authorization", "Content-Type", "Accept", "X-Requested-With")
                : List.of("Content-Type", "Accept", "X-Requested-With", "X-Scope-Expected-Tenant"));
        config.setExposedHeaders(List.of("X-Request-Id"));
        config.setMaxAge(600L);
        UrlBasedCorsConfigurationSource source = new UrlBasedCorsConfigurationSource();
        source.registerCorsConfiguration("/**", config);
        return new CorsWebFilter(source);
    }
}
