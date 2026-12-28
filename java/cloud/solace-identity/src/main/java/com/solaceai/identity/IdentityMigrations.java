package com.solaceai.identity;

import org.springframework.beans.factory.InitializingBean;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;
import org.springframework.stereotype.Component;
import javax.sql.DataSource;
import java.nio.charset.StandardCharsets;

/** Local service-owned migrations. H2 DDL commits implicitly, so V1 is restartable. */
@Component
public class IdentityMigrations implements InitializingBean {
    private final DataSource source;
    private final JdbcTemplate db;
    public IdentityMigrations(DataSource source,JdbcTemplate db) { this.source=source;this.db=db; }
    @Override public void afterPropertiesSet() throws Exception {
        db.execute("create table if not exists identity_schema_history(version_number integer primary key, checksum varchar(64) not null)");
        var script=new ClassPathResource("db/migration/V1__identity.sql");
        byte[] bytes;
        try(var stream=script.getInputStream()) { bytes=stream.readAllBytes(); }
        String checksum=IdentityService.hash(new String(bytes,StandardCharsets.UTF_8));
        var applied=db.queryForList("select checksum from identity_schema_history where version_number=1",String.class);
        if(applied.isEmpty()) {
            com.solaceai.tcc.ServiceSchema.apply(source,bytes);
            db.update("insert into identity_schema_history(version_number,checksum) values(1,?)",checksum);
        } else if(!checksum.equals(applied.getFirst())) {
            throw new IllegalStateException("Identity migration checksum mismatch");
        }
        byte[] v2;
        try(var in=new ClassPathResource("db/migration/V2__duty.sql").getInputStream()) { v2=in.readAllBytes(); }
        String v2sum=java.util.HexFormat.of().formatHex(java.security.MessageDigest.getInstance("SHA-256").digest(v2));
        var appliedV2=db.queryForList("select checksum from identity_schema_history where version_number=2",String.class);
        if(appliedV2.isEmpty()) {
            com.solaceai.tcc.ServiceSchema.apply(source,v2);
            db.update("insert into identity_schema_history(version_number,checksum) values(2,?)",v2sum);
        } else if(!v2sum.equals(appliedV2.getFirst())) throw new IllegalStateException("V2 migration checksum mismatch");
        byte[] v3;
        try(var in=new ClassPathResource("db/migration/V3__account_credentials.sql").getInputStream()) { v3=in.readAllBytes(); }
        String v3sum=java.util.HexFormat.of().formatHex(java.security.MessageDigest.getInstance("SHA-256").digest(v3));
        var appliedV3=db.queryForList("select checksum from identity_schema_history where version_number=3",String.class);
        if(appliedV3.isEmpty()) {
            com.solaceai.tcc.ServiceSchema.apply(source,v3);
            db.update("insert into identity_schema_history(version_number,checksum) values(3,?)",v3sum);
        } else if(!v3sum.equals(appliedV3.getFirst())) throw new IllegalStateException("V3 migration checksum mismatch");
        new ResourceDatabasePopulator(new ClassPathResource("tcc/schema.sql")).execute(source);
    }
}
