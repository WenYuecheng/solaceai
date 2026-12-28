package com.solaceai.notify;
import com.rabbitmq.client.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;
import org.apache.skywalking.apm.toolkit.trace.*;
import tools.jackson.databind.ObjectMapper;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import com.solaceai.notify.Contracts.*;

@Component
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("'${solace.notify.owner}' == 'notify'")
@org.springframework.context.annotation.Profile({"p3","test"})
@ConditionalOnProperty(name={"solace.p3-enabled","solace.p4-enabled"},havingValue="true")
public class Broker {
    private final CareClient care;
    private final NotifyStore store;
    private final ObjectMapper json;
    private final ConnectionFactory factory=new ConnectionFactory();
    private final String queue;
    public Broker(CareClient care,NotifyStore store,ObjectMapper json,
            @Value("${solace.notify.rabbit-host}") String host,@Value("${solace.notify.rabbit-port}") int port,
            @Value("${solace.notify.rabbit-user}") String user,@Value("${solace.notify.rabbit-password}") String pass,
            @Value("${solace.notify.queue}") String queue) {
        this.care=care;this.store=store;this.json=json;this.queue=queue;
        factory.setHost(host);factory.setPort(port);factory.setUsername(user);factory.setPassword(pass);
        factory.setConnectionTimeout(2000);factory.setHandshakeTimeout(3000);factory.setAutomaticRecoveryEnabled(false);
    }
    private static Map<String,Object> carrier(ContextCarrierRef c) {
        Map<String,Object> headers=new HashMap<>();
        var i=c.items();
        while(i.hasNext()) { i=i.next(); if(i.getHeadValue()!=null) headers.put(i.getHeadKey(),i.getHeadValue()); }
        return headers;
    }
    void publish(Channel ch,String destination,Event event,int attempt) throws Exception {
        var carrier=new ContextCarrierRef();
        Tracer.createExitSpan("notify/rabbit/publish",carrier,"rabbitmq");
        try {
            Map<String,Object> headers=carrier(carrier);headers.put("attempt",attempt);
            var props=new AMQP.BasicProperties.Builder().contentType("application/json").deliveryMode(2).headers(headers).build();
            AtomicBoolean returned=new AtomicBoolean();
            ReturnListener callback=(code,reply,exchange,route,returnedProps,body)->returned.set(true);
            ch.addReturnListener(callback);
            try {
                ch.basicPublish("",destination,true,props,json.writeValueAsBytes(event));
                ch.waitForConfirmsOrDie(5000);
                if(returned.get()) throw new IllegalStateException("Unroutable");
            } finally { ch.removeReturnListener(callback); }
        } finally { Tracer.stopSpan(); }
    }
    static int attempt(Object value) {
        if(!(value instanceof Number n)) return 0;
        return (int)Math.max(0,Math.min(2,n.longValue()));
    }
    private static class NoDuty extends RuntimeException {}
    boolean consume(Channel ch) throws Exception {
        GetResponse msg=ch.basicGet(queue,false);
        if(msg==null) return false;
        long tag=msg.getEnvelope().getDeliveryTag();
        var headers=msg.getProps().getHeaders();
        var carrier=new ContextCarrierRef();
        var i=carrier.items();
        while(i.hasNext()) { i=i.next(); Object v=headers==null?null:headers.get(i.getHeadKey()); if(v!=null) i.setHeadValue(v.toString()); }
        Tracer.createEntrySpan("notify/rabbit/consume",carrier);
        try {
            Event event;
            try { event=json.readValue(msg.getBody(),Event.class); }
            catch(Exception invalid) { store.poison(); ch.basicAck(tag,false); return true; }
            if(event==null||!event.valid()) { store.poison(); ch.basicAck(tag,false); return true; }
            if(store.hasEvent(event)) { ch.basicAck(tag,false); return true; }
            int attempt=attempt(headers==null?null:headers.get("attempt"));
            try {
                Risk risk=care.risk(event);
                if(risk.recipients().isEmpty() && !store.hasEvent(event)) throw new NoDuty();
                store.accept(event,risk);
                ch.basicAck(tag,false);
            } catch(Exception failure) {
                if(attempt>=2) {
                    store.dead(event,failure instanceof NoDuty?"NO_DUTY":"VALIDATION_OR_STORE_FAILED");
                    publish(ch,queue+".dead",event,attempt);
                } else publish(ch,queue,event,attempt+1);
                ch.basicAck(tag,false);
            }
        } finally { Tracer.stopSpan(); }
        return true;
    }
    void publishClaim(Channel ch,Claim claim) throws Exception {
        if(claim.event()==null||!claim.event().valid()||claim.receipt()==null) throw new IllegalStateException("Invalid claim");
        publish(ch,queue,claim.event(),0);
        care.confirm(claim.receipt());
    }
    @Scheduled(fixedDelayString="${solace.notify.poll-ms:1500}")
    public void tick() {
        try(Connection con=factory.newConnection();Channel ch=con.createChannel()) {
            ch.queueDeclare(queue+".dead",true,false,false,null);
            var args=new HashMap<String,Object>();args.put("x-dead-letter-exchange","");args.put("x-dead-letter-routing-key",queue+".dead");
            ch.queueDeclare(queue,true,false,false,args);ch.confirmSelect();
            for(int batch=0;batch<50;batch++) try {
                Claim claim=care.claim();
                if(!claim.available()) break;
                if(claim.available()) {
                    publishClaim(ch,claim);
                }
            } catch(Exception unavailable) {
                // A failed publish is left to the care lease to recover.
                break;
            }
            for(int batch=0;batch<100 && consume(ch);batch++) {}
        } catch(Exception ignored) {
            // No payload, credentials or addresses in logs. Unacked messages are requeued on close.
        }
    }
}
