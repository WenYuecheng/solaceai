package com.solaceai.care;

import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;
import java.nio.file.*;

@Component
@org.springframework.context.annotation.Profile({"test","p3"})
@org.springframework.boot.autoconfigure.condition.ConditionalOnExpression("${solace.p3-enabled:false} and ${solace.care.import-enabled:false}")
public class CareImportRunner implements ApplicationRunner {
    private final CareImport importer;
    private final ObjectMapper json;
    private final String path,checksum;
    private final boolean commit;
    public CareImportRunner(CareImport importer,ObjectMapper json,@Value("${solace.care.import-path}") String path,
            @Value("${solace.care.import-sha256}") String checksum,@Value("${solace.care.import-commit:false}") boolean commit) {
        this.importer=importer;this.json=json;this.path=path;this.checksum=checksum;this.commit=commit;
    }
    @Override public void run(org.springframework.boot.ApplicationArguments args) throws Exception {
        Path file=Path.of(path);
        if(Files.size(file)>10_000_000) throw new IllegalArgumentException("Import exceeds limit");
        byte[] bytes=Files.readAllBytes(file);
        if(!CareStore.hash(new String(bytes,java.nio.charset.StandardCharsets.UTF_8)).equals(checksum))
            throw new IllegalArgumentException("Import checksum mismatch");
        importer.apply(json.readValue(bytes,CareImport.Manifest.class),checksum,commit);
    }
}
