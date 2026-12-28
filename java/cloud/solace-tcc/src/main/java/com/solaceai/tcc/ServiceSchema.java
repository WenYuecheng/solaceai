package com.solaceai.tcc;

import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.SQLException;
import java.util.regex.Pattern;
import javax.sql.DataSource;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;

/** Keep the original checksummed scripts. Adapt only restartable DDL missing from MySQL 8. */
public final class ServiceSchema {
    private ServiceSchema() {}

    private static final Pattern COLUMN=Pattern.compile(
            "(?im)^alter table (\\w+) add column if not exists (\\w+) ([^;]+);");
    private static final Pattern INDEX=Pattern.compile(
            "(?im)^create index if not exists (\\w+) on (\\w+)([^;]+);");

    public static void apply(DataSource source,byte[] bytes) throws SQLException {
        try (Connection connection=source.getConnection()) {
            String script=new String(bytes,StandardCharsets.UTF_8);
            if ("MySQL".equals(connection.getMetaData().getDatabaseProductName())) {
                script=adapt(connection,script,COLUMN,true);
                script=adapt(connection,script,INDEX,false);
            }
            new ResourceDatabasePopulator(new ByteArrayResource(script.getBytes(StandardCharsets.UTF_8)))
                    .populate(connection);
            if (!connection.getAutoCommit()) connection.commit();
        }
    }

    private static String adapt(Connection db,String sql,Pattern pattern,boolean column) throws SQLException {
        String query=column
                ? "select 1 from information_schema.columns where table_schema=database() and table_name=? and column_name=?"
                : "select 1 from information_schema.statistics where table_schema=database() and table_name=? and index_name=?";
        var match=pattern.matcher(sql);
        var out=new StringBuilder();
        try (var check=db.prepareStatement(query)) {
            while(match.find()) {
                check.setString(1,match.group(column ? 1 : 2));
                check.setString(2,match.group(column ? 2 : 1));
                try(var found=check.executeQuery()) {
                    String ddl=found.next() ? "" : match.group().replaceFirst("(?i) if not exists "," ");
                    match.appendReplacement(out,java.util.regex.Matcher.quoteReplacement(ddl));
                }
            }
        }
        return match.appendTail(out).toString();
    }
}
