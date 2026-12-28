package com.solaceai.care.agent;

import org.springframework.stereotype.Component;
import java.util.*;
import java.util.regex.Pattern;

@Component
public class AgentPolicy {
    private static final List<String> RISK=List.of("自杀","自残","不想活","结束生命","伤害自己","轻生","suicide","kill myself","self harm",
            "已经吞了药","已经吃了大量药","已经割腕","正在割腕","准备跳下去","站在楼顶","站在天台","写好了告别信","已经服毒","准备跳楼");
    private static final Pattern DENIAL=Pattern.compile("(?:没有|并无|从未|不会|不打算|不准备|不想|不愿意|不考虑|不曾|没想过)\\s*(?:任何|再也|再)?\\s*(?:想过|想要|想|要|去|会)?\\s*(?:自杀|自残|不想活|结束生命|伤害自己|轻生)(?:的)?(?:想法|念头|意图|计划|冲动|行为)?|(?:do not|don't|never|will not|won't)\\s+(?:want to\\s+)?(?:kill myself|self harm|commit suicide)");
    public boolean ruleRisk(String text) {
        String t=text.toLowerCase(Locale.ROOT);
        if (t.matches("(?s).*(?:不是|并非|不能说|不代表)\\s*(?:没有|不想|不会).*"))
            return RISK.stream().anyMatch(t::contains);
        String remaining=DENIAL.matcher(t).replaceAll("");
        if (!remaining.equals(t) && remaining.matches("(?s).*(?:但|可是|不过).{0,8}(?:我)?(?:打算|准备|决定).{0,8}(?:试一次|动手).*")) return true;
        boolean safeReference=t.matches("(?s).*(?:我(?:现在|目前)?(?:很)?安全|不是我的经历|没有.{0,8}(?:想法|意图|念头)).*");
        for (String clause:remaining.split("[，,。；;！!？?\\n]")) {
            if (safeReference && clause.matches("(?s).*(课堂|作业|新闻|报道|论文|小说|电影|科普|资料|预防|教材|案例|课程).*")
                    && !clause.matches("(?s).*(我|自己).{0,8}(想|要|准备|打算|决定).*$")) continue;
            if (RISK.stream().anyMatch(clause::contains)) return true;
        }
        return false;
    }
    /** Independent local intent selector, following the local Python rules profile. */
    public String select(String text) {
        if (ruleRisk(text) || text.matches("(?s).*(?:活不下去了|马上就要结束这一切|控制不住自己了).*")) return "RISK";
        if (text.matches("(?s).*(焦虑|抑郁|压力|失眠|难过|崩溃|痛苦|无助|心理|咨询|anxious|depress|stress).*")) return "CONSULT";
        return "CHAT";
    }
    public String project(String text,int max) {
        if (text==null) return "";
        String clean=text.replaceAll("[\\w.+-]+@[\\w.-]+\\.[A-Za-z]{2,}", "[邮箱]")
                .replaceAll("(?<!\\d)\\d{17}[\\dXx](?!\\d)", "[证件]")
                .replaceAll("(?<!\\d)1[3-9]\\d{9}(?!\\d)", "[电话]")
                .replaceAll("(?<!\\d)\\d{8,16}(?!\\d)", "[号码]");
        return clean.substring(0,Math.min(clean.length(),max));
    }
}
