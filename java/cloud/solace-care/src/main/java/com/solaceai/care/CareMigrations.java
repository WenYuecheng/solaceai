package com.solaceai.care;

import org.springframework.beans.factory.InitializingBean;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;
import javax.sql.DataSource;
import java.security.MessageDigest;
import java.util.HexFormat;

@Component
public class CareMigrations implements InitializingBean {
    private final DataSource source;
    private final JdbcTemplate db;
    public CareMigrations(DataSource source,JdbcTemplate db) { this.source=source;this.db=db; }
    @Override public void afterPropertiesSet() throws Exception {
        db.execute("create table if not exists care_schema_history(version_number integer primary key, checksum varchar(64) not null)");
        for(int version=1;version<=3;version++) apply(version);
    }
    private void apply(int version) throws Exception {
        byte[] script;
        try(var in=new ClassPathResource("db/migration/V"+version+"__care.sql").getInputStream()) {
            script=in.readAllBytes();
        }
        String checksum=HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(script));
        var previous=db.queryForList("select checksum from care_schema_history where version_number=?",String.class,version);
        if(previous.isEmpty()) {
            com.solaceai.tcc.ServiceSchema.apply(source,script);
            try { db.update("insert into care_schema_history(version_number,checksum) values(?,?)",version,checksum); }
            catch(org.springframework.dao.DuplicateKeyException e) {
                if(!checksum.equals(db.queryForObject("select checksum from care_schema_history where version_number=?",String.class,version))) throw e;
            }
        } else if(!checksum.equals(previous.getFirst())) throw new IllegalStateException("Care migration checksum mismatch: "+version);
    }
}
