package com.solaceai.identity;

import org.springframework.beans.factory.ObjectProvider;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Propagation;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.dao.DuplicateKeyException;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.Locale;

@Service
public class CodeSecurity {
    private final JdbcTemplate db;
    private final ObjectProvider<CodeDelivery> delivery;
    private final BCryptPasswordEncoder encoder=new BCryptPasswordEncoder();
    private final SecureRandom random=new SecureRandom();
    public CodeSecurity(JdbcTemplate db,ObjectProvider<CodeDelivery> delivery) { this.db=db;this.delivery=delivery; }
    static long now() { return Instant.now().getEpochSecond(); }
    static ResponseStatusException limited() { return new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS); }
    static ResponseStatusException invalid() { return new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY); }
    static String email(String value) {
        if(value==null) throw invalid();
        String e=value.strip().toLowerCase(Locale.ROOT);
        if(e.length()>254 || e.contains("..") || !e.matches("[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\\.[A-Za-z]{2,63}")) throw invalid();
        return e;
    }
    @Transactional(propagation=Propagation.REQUIRES_NEW)
    public long budget(String namespace,String subject,int max,long seconds) {
        String key=IdentityService.hash(namespace+":"+subject);
        long time=now();
        var rows=db.queryForList("select expires_at from identity_rate where rate_key=? for update",Long.class,key);
        if(rows.isEmpty()) {
            try { db.update("insert into identity_rate(rate_key,attempts,expires_at) values(?,1,?)",key,time+seconds); }
            catch(DuplicateKeyException e) { throw limited(); }
        } else if(rows.getFirst()<=time) {
            db.update("update identity_rate set attempts=1,expires_at=? where rate_key=?",time+seconds,key);
        } else {
            int count=db.queryForObject("select attempts from identity_rate where rate_key=?",Integer.class,key);
            if(count>=max) throw limited();
            db.update("update identity_rate set attempts=attempts+1 where rate_key=?",key);
        }
        return rows.isEmpty() || rows.getFirst()<=time ? time+seconds : rows.getFirst();
    }
    // A successful attempt releases only its own slot in the same window.
    public void releaseSuccessfulLogin(String subject,long window) {
        db.update("update identity_rate set attempts=attempts-1 where rate_key=? and expires_at=? and attempts>0",
                IdentityService.hash("password-login:"+subject),window);
    }
    public void send(String purpose,String email,boolean eligible) {
        CodeDelivery transport=delivery.getIfAvailable();
        if(transport==null || !transport.available()) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
        // Persist before delivery. Failed delivery invalidates the challenge.
        String code=String.format(Locale.ROOT,"%06d",random.nextInt(1000000));
        String key=IdentityService.hash(purpose+":"+email);
        String encoded=encoder.encode(code);
        reserve(key,encoded);
        if(!eligible) { db.update("update identity_challenge set consumed=true where challenge_key=? and code_hash=?",key,encoded); return; }
        try { transport.deliver(email,code); }
        catch(RuntimeException e) {
            db.update("update identity_challenge set consumed=true where challenge_key=? and code_hash=?",key,encoded);
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
        }
    }
    private void reserve(String key,String hash) {
        reserveTransactional(key,hash);
    }
    private void reserveTransactional(String key,String hash) {
        synchronized(this) {
            long time=now();
            var rows=db.queryForList("select sent_at from identity_challenge where challenge_key=?",Long.class,key);
            if(!rows.isEmpty() && rows.getFirst()>time-60) throw limited();
            if(rows.isEmpty()) {
                try { db.update("insert into identity_challenge(challenge_key,code_hash,sent_at,expires_at,attempts,consumed) values(?,?,?,?,0,false)",key,hash,time,time+300); }
                catch(DuplicateKeyException e) { throw limited(); }
            } else {
                int updated=db.update("update identity_challenge set code_hash=?,sent_at=?,expires_at=?,attempts=0,consumed=false where challenge_key=? and sent_at<=?",hash,time,time+300,key,time-60);
                if(updated!=1) throw limited();
            }
        }
    }
    @Transactional(propagation=Propagation.REQUIRES_NEW)
    public boolean consume(String purpose,String email,String code) {
        if(code==null || !code.matches("[0-9]{6}")) throw invalid();
        String key=IdentityService.hash(purpose+":"+email);
        var rows=db.query("select code_hash,expires_at,attempts,consumed from identity_challenge where challenge_key=? for update",
            (r,n)->new Object[]{r.getString(1),r.getLong(2),r.getInt(3),r.getBoolean(4)},key);
        if(rows.isEmpty()) return false;
        var r=rows.getFirst();
        if((long)r[1]<=now() || (int)r[2]>=5 || (boolean)r[3]) return false;
        boolean ok=encoder.matches(code,(String)r[0]);
        db.update("update identity_challenge set attempts=attempts+1,consumed=? where challenge_key=?",ok,key);
        return ok;
    }
}
