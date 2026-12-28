package com.solaceai.framework.governance;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration(proxyBeanMethods = false)
public class IngressCorrelationConfiguration {
    @Bean public RequestCorrelationFilter requestCorrelationFilter() { return new RequestCorrelationFilter(); }
}
