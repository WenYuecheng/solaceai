package com.solaceai.knowledge;

import java.nio.file.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.TimeUnit;
import tools.jackson.databind.ObjectMapper;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;

/** Runs the existing Python Docling CLI in a disposable directory, with a bounded lifetime. */
public class DoclingParser {
    private final String python,root;
    private final ObjectMapper json;
    public DoclingParser(String python,String root,ObjectMapper json) { this.python=python;this.root=root;this.json=json; }
    public String parse(String name,byte[] bytes) {
        KnowledgeStore.valid(name!=null && name.length()<=240 && !name.contains("/") && !name.contains("\\") && bytes.length>0 && bytes.length<=10*1024*1024);
        String ext=name.substring(name.lastIndexOf('.')+1).toLowerCase(Locale.ROOT);
        KnowledgeStore.valid(Set.of("txt","md","pdf","docx").contains(ext));
        if(ext.equals("txt") || ext.equals("md")) return new String(bytes,StandardCharsets.UTF_8);
        if(python.isBlank() || root.isBlank()) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Docling not configured");
        Path dir=null; Process process=null;
        try {
            dir=Files.createTempDirectory("solace-docling-");
            Path input=dir.resolve("input."+ext), output=dir.resolve("output.md");
            Files.write(input,bytes);
            var builder=new ProcessBuilder(python,"-m","app.services.document_conversion",input.toString(),"--output",output.toString(),"--isolated");
            builder.directory(Path.of(root).toFile());
            var env=builder.environment(); env.clear();
            env.put("PATH","/usr/bin:/bin"); env.put("HF_HUB_OFFLINE","1"); env.put("TRANSFORMERS_OFFLINE","1");
            env.put("PYTHONPATH",root); env.put("HOME",dir.toString());
            builder.redirectError(ProcessBuilder.Redirect.DISCARD);builder.redirectOutput(ProcessBuilder.Redirect.DISCARD);
            process=builder.start();
            if(!process.waitFor(180,TimeUnit.SECONDS) || process.exitValue()!=0) throw new IllegalStateException();
            var metadata=json.readTree(Files.readString(dir.resolve("output.metadata.json")));
            var hash=java.util.HexFormat.of().formatHex(java.security.MessageDigest.getInstance("SHA-256").digest(bytes));
            if(!hash.equals(metadata.path("content_hash").asText()) || !"docling".equals(metadata.path("parser").asText())) throw new IllegalStateException();
            return Files.readString(output);
        } catch(InterruptedException e) {
            Thread.currentThread().interrupt(); throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Parsing interrupted");
        } catch(Exception e) { throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Docling failed"); }
        finally {
            if(process!=null && process.isAlive()) { process.descendants().forEach(ProcessHandle::destroyForcibly); process.destroyForcibly(); }
            if(dir!=null) try(var paths=Files.walk(dir)) {
                paths.sorted(Comparator.reverseOrder()).forEach(p->{try { Files.deleteIfExists(p); } catch(Exception ignored) {}});
            } catch(Exception ignored) {}
        }
    }
}
