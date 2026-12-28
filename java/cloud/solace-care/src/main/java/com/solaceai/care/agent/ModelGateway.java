package com.solaceai.care.agent;

import com.solaceai.care.AgentPort.Message;
import java.util.List;

public interface ModelGateway {
    /** Negative token counts mean the provider did not supply usage. */
    record Completion(String text,long promptTokens,long completionTokens,long firstModelOutputMillis) {
        public Completion(String text,long promptTokens,long completionTokens) { this(text,promptTokens,completionTokens,-1); }
    }
    Completion complete(String path, boolean authorized, String alias, List<Message> messages);
}
