package com.solaceai.care;

import java.util.*;

/** Bounded metadata only. No model output, request text, arguments or evidence. */
final class RunTrace {
    record Step(String stage,String outcome) {}
    static final Set<String> TOOLS=Set.of("search_memory","search_knowledge","hospital_search");
    private static final Set<String> STAGES=Set.of("risk","selection","context","response","review","model_timing","decide");
    private static final Set<String> OUTCOMES=Set.of("started","over_budget","compacted","summary_unavailable","structured_review_rejected","completed","degraded","received",
            "local_classifier","classifier_unavailable","invalid_classifier_label","normal","compact","critical",
            "local_rule_checked","local_rule_rejected","model_structured_review","structured_review_unavailable",
            "local_safe_template","consult","chat","risk");
    final List<Step> steps=new ArrayList<>();
    void capture(Object data) {
        if(steps.size()>=48 || !(data instanceof Map<?,?> map) || !(map.get("node") instanceof String stage)
                || !(STAGES.contains(stage)||TOOLS.contains(stage))) return;
        String outcome=Objects.toString(map.get("status"),"");
        steps.add(new Step(stage,OUTCOMES.contains(outcome)?outcome:"other"));
    }
}
