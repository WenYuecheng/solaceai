package com.solaceai.notify;
import java.util.List;
public final class Contracts {
    private Contracts() {}
    public record Event(String tenant,String eventId,String type,int version) {
        public boolean valid() { return id(tenant)&&id(eventId)&&"CARE_RISK_REGISTERED".equals(type)&&version==1; }
    }
    public record Receipt(String eventId,String owner,long version) {}
    public record Claim(boolean available,Event event,Receipt receipt) {}
    public record Risk(String tenant,String eventId,List<String> recipients) {}
    public static boolean id(String s) { return s!=null && s.matches("[A-Za-z0-9_-]{1,100}"); }
}
