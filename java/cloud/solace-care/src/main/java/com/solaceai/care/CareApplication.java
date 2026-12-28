package com.solaceai.care;

import org.springframework.cloud.openfeign.EnableFeignClients;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@EnableFeignClients(basePackages="com.solaceai.care.agent")
@org.springframework.scheduling.annotation.EnableScheduling
@SpringBootApplication
public class CareApplication {
    public static void main(String[] args) { SpringApplication.run(CareApplication.class,args); }
}
