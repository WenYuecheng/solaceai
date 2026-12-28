package com.solaceai.care;

import java.util.List;

/** Care owns persistence and authorization. The agent receives a scoped snapshot. */
public interface AgentPort {
    record Input(String tenantId,String memberId,String sessionId,String runId,String text,String modelPath,
                 boolean cloudAuthorized,String memory,String summary,List<Message> history) {}
    record Message(String role,String content) {}
    record Evidence(String id,String title,String text) {}
    record Result(String answer,List<Evidence> evidence,String report,String summary,int coveredMessages) {
        public Result(String answer,List<Evidence> evidence,String report,String summary) {
            this(answer,evidence,report,summary,0);
        }
    }
    interface Observer {
        /** Synchronous durable registration; failure must abort processing. */
        void risk(String source);
        default boolean cancelled() { return false; }
        default java.util.Optional<String> restore(String node,String key) { return java.util.Optional.empty(); }
        default void checkpoint(String node,String key,String value) {}
        void event(String type,Object data);
    }
    Result run(Input input, Observer observer);
}
