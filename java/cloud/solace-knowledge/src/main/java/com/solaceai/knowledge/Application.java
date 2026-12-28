package com.solaceai.knowledge;

import com.solaceai.tcc.TccInternalController;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Import;
import org.springframework.context.annotation.Bean;
import org.springframework.jdbc.core.JdbcTemplate;

@SpringBootApplication
@Import(TccInternalController.class)
public class Application {
    public static void main(String[] args) { SpringApplication.run(Application.class, args); }
    @Bean public KnowledgeParticipant participant(JdbcTemplate db) { return new KnowledgeParticipant(db); }
}
