package com.solaceai.api.legacy;

import java.util.Map;
import org.springframework.cloud.openfeign.FeignClient;
import org.springframework.web.bind.annotation.GetMapping;

/** Non-sensitive, bounded legacy service availability check. */
@FeignClient(name = "solace-legacy", contextId = "legacyHealth")
public interface LegacyHealthClient {
    @GetMapping("/actuator/health")
    Map<String, Object> health();
}
