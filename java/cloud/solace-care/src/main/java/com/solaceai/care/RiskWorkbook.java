package com.solaceai.care;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.*;

/** Read-only, bounded workbook. Every cell is an inline string or a number. */
final class RiskWorkbook {
    private RiskWorkbook() {}
    private static void entry(ZipOutputStream zip,String name,String xml) throws IOException {
        zip.putNextEntry(new ZipEntry(name));
        zip.write(xml.getBytes(StandardCharsets.UTF_8));
        zip.closeEntry();
    }
    private static String safe(String s) {
        return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\"","&quot;");
    }
    private static String cell(String text) {
        return "<c t=\"inlineStr\"><is><t>"+safe(text)+"</t></is></c>";
    }
    static void write(OutputStream output,List<Map<String,Object>> rows) throws IOException {
        if(rows.size()>5000) throw new IllegalArgumentException("Too many rows");
        try(var zip=new ZipOutputStream(output,StandardCharsets.UTF_8)) {
            entry(zip,"[Content_Types].xml","""
                <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
                <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
                <Default Extension="xml" ContentType="application/xml"/>
                <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
                <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
                </Types>""");
            entry(zip,"_rels/.rels","""
                <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
                <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
                </Relationships>""");
            entry(zip,"xl/workbook.xml","""
                <workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
                <sheets><sheet name="Risks" sheetId="1" r:id="rId1"/></sheets></workbook>""");
            entry(zip,"xl/_rels/workbook.xml.rels","""
                <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
                <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
                </Relationships>""");
            StringBuilder sheet=new StringBuilder("<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\"><sheetData><row>");
            for(String heading:List.of("eventId","source","status","createdAt")) sheet.append(cell(heading));
            sheet.append("</row>");
            Set<String> sources=Set.of("rule","rules","classification","classifier","intent","selector","review","unknown");
            Set<String> states=Set.of("PENDING","CREATED","REVIEW","REVIEWED","RESOLVED");
            for(var row:rows) {
                String id=Objects.toString(row.get("eventId"),""),source=Objects.toString(row.get("source"),""),state=Objects.toString(row.get("status"),"");
                if(!id.matches("[A-Za-z0-9_-]{1,100}") || !sources.contains(source) || !states.contains(state)
                    || !(row.get("createdAt") instanceof Number time) || time.longValue()<0)
                    throw new IllegalArgumentException("Invalid risk metadata");
                sheet.append("<row>").append(cell(id)).append(cell(source)).append(cell(state))
                    .append("<c><v>").append(time.longValue()).append("</v></c></row>");
            }
            sheet.append("</sheetData></worksheet>");
            entry(zip,"xl/worksheets/sheet1.xml",sheet.toString());
            zip.finish();
        }
    }
}
