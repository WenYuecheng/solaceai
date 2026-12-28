package com.solaceai.gateway;

import org.springframework.cloud.gateway.route.RouteLocator;
import org.springframework.cloud.gateway.route.builder.RouteLocatorBuilder;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class GatewayRoutes {
    @Bean
    RouteLocator publicRoutes(RouteLocatorBuilder routes, GatewayRoutePolicy policy) {
        return routes.routes()
                .route("identity", r -> r.predicate(exchange -> policy.identity(
                        exchange.getRequest().getMethod().name(), exchange.getRequest().getPath().value()))
                        .filters(f -> f.preserveHostHeader()).uri("lb://solace-identity"))
                .route("knowledge", r -> r.predicate(exchange -> policy.knowledge(
                        exchange.getRequest().getMethod().name(), exchange.getRequest().getPath().value()))
                        .filters(f -> f.preserveHostHeader()).uri("lb://solace-knowledge"))
                .route("care", r -> r.predicate(exchange -> policy.care(
                        exchange.getRequest().getMethod().name(), exchange.getRequest().getPath().value()))
                        .filters(f -> f.preserveHostHeader()).uri("lb://solace-care"))
                .route("notify", r -> r.predicate(exchange -> policy.notify(
                        exchange.getRequest().getMethod().name(), exchange.getRequest().getPath().value()))
                        .filters(f -> f.preserveHostHeader()).uri("lb://solace-notify"))
                .route("legacy", r -> r.predicate(exchange -> policy.legacy(
                        exchange.getRequest().getMethod().name(), exchange.getRequest().getPath().value()))
                        .filters(f -> f.preserveHostHeader()).uri("lb://solace-legacy"))
                .build();
    }
}
