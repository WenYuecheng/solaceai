package com.solaceai.tenant;

import com.solaceai.tcc.TccInternalController;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Import;
import org.springframework.cloud.openfeign.EnableFeignClients;
import org.springframework.scheduling.annotation.EnableScheduling;
import org.springframework.context.annotation.Bean;
import org.springframework.jdbc.core.JdbcTemplate;

@SpringBootApplication
@EnableScheduling
@EnableFeignClients(clients={RemoteBranches.Identity.class,RemoteBranches.Knowledge.class})
@Import(TccInternalController.class)
public class Application {
    public static void main(String[] args) { SpringApplication.run(Application.class, args); }
    @Bean public TenantParticipant participant(JdbcTemplate db) { return new TenantParticipant(db); }
}
