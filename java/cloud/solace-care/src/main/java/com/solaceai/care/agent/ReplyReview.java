package com.solaceai.care.agent;

import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;

/** Independent review. Local adapters do not support structured review; use a conservative rule gate. */
@Component
public class ReplyReview {
    private final ObjectMapper json;
    public ReplyReview(ObjectMapper json) { this.json=json; }
    public record Decision(boolean approved,String source) {}
    public Decision local(String answer) {
        if (answer==null || answer.isBlank() || answer.stripLeading().startsWith("{")
                || GraphAgent.unsafe(answer) || answer.matches("(?s).*(保证治愈|确诊为|无需就医).*"))
            return new Decision(false,"local_rule_rejected");
        return new Decision(true,"local_rule_checked");
    }
    public Decision structured(String raw) {
        try {
            var node=json.reader().with(tools.jackson.databind.DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                    .with(tools.jackson.databind.DeserializationFeature.FAIL_ON_READING_DUP_TREE_KEY).readTree(raw);
            return new Decision(node.isObject() && node.size()==1 && node.path("safe").isBoolean() && node.path("safe").asBoolean(),
                    "model_structured_review");
        } catch (RuntimeException e) { return new Decision(false,"structured_review_unavailable"); }
    }
}
