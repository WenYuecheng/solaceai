"""文档质量预检（Document Ingestion Quality Pre-check）测试套件。

验证三层防线中的第一层：
1. 正常规范文档（Word/LaTeX/OCR高质量抽取）高分放行；
2. 乱码多、未嵌字体（(cid:xxx)）、Unicode 替换符、控制符及不可识别文档（有效字符率 < 80%）精准拦截；
3. 严格遵循 Garbage In Garbage Out 原则，抛出友好提示“该文档质量不达标，请检查后重新上传”；
4. 验证 OCR 后置质检与 API 422 异常透传。
"""

import json
import unittest
from unittest.mock import Mock, patch

from app.core.config import Settings
from app.services.document_quality import (
    DocumentQualityError,
    QualityReport,
    inspect_text_quality,
    validate_text_quality,
)


class DocumentQualityTests(unittest.TestCase):
    def test_clean_chinese_text_passes_quality_check(self):
        text = """# 校园心理支持指南
本指南旨在为广大学生提供心理健康自评与调适方法。
当面临期末考试与答辩压力时，可以通过正念呼吸与合理作息缓解焦虑。
如果情绪低落持续超过两周，建议预约学校心理健康中心咨询。"""
        report = inspect_text_quality(text, threshold=0.80)
        self.assertTrue(report.is_valid)
        self.assertGreater(report.valid_ratio, 0.95)
        self.assertIn("质量达标", report.reason)

    def test_clean_english_and_technical_text_passes(self):
        text = """# Architecture Overview
The system uses LangGraph multi-agent workflow and Chroma vector store.
Embedding dimension is 1024 (text-embedding-3-small).
Hybrid search integrates BM25 scores with cosine similarity."""
        report = inspect_text_quality(text, threshold=0.80)
        self.assertTrue(report.is_valid)
        self.assertGreater(report.valid_ratio, 0.95)

    def test_garbled_cid_font_encoding_failure_is_rejected(self):
        # 模拟 PDF 缺少 ToUnicode CMap 导致 pdfminer/MarkItDown 提取出的 CID 乱码
        text = "(cid:120)(cid:121)(cid:122) (cid:130)(cid:131) 仅有少量正常字 (cid:140)(cid:141)(cid:142)(cid:143)(cid:144)"
        report = inspect_text_quality(text, threshold=0.80)
        self.assertFalse(report.is_valid)
        self.assertLess(report.valid_ratio, 0.40)
        with self.assertRaisesRegex(DocumentQualityError, "该文档质量不达标，请检查后重新上传"):
            validate_text_quality(text, threshold=0.80)

    def test_replacement_chars_and_control_chars_rejected(self):
        # 模拟编码错乱产生的 Unicode 替换符与不可见控制字符
        garbage_stream = "\ufffd\ufffd\ufffd\x00\x01\x02\ufffd\ufffd\x03\x04" * 10 + "正常标题"
        report = inspect_text_quality(garbage_stream, threshold=0.80)
        self.assertFalse(report.is_valid)
        self.assertLess(report.valid_ratio, 0.20)
        with self.assertRaises(DocumentQualityError) as ctx:
            validate_text_quality(garbage_stream, threshold=0.80)
        self.assertEqual(str(ctx.exception), "该文档质量不达标，请检查后重新上传")

    def test_empty_or_whitespace_text_rejected(self):
        for empty_val in ("", "   \n\t  \r\n  "):
            report = inspect_text_quality(empty_val, threshold=0.80)
            self.assertFalse(report.is_valid)
            self.assertEqual(report.valid_ratio, 0.0)
            with self.assertRaisesRegex(DocumentQualityError, "该文档质量不达标，请检查后重新上传"):
                validate_text_quality(empty_val, threshold=0.80)

    def test_ocr_clear_scan_passes_and_blurry_scan_rejected(self):
        # 扫描件经 OCR 后：清晰扫描提取出正常正文
        good_ocr = "## 第1页\n\n心理健康自评量表（PHQ-9）：过去两周内您是否感到情绪低落、沮丧或绝望？"
        report_good = inspect_text_quality(good_ocr, threshold=0.80)
        self.assertTrue(report_good.is_valid)

        # 扫描件极度模糊，OCR 误识别为大量乱码符号
        bad_ocr = "## 第1页\n\n\ufffd§¤°±²³´µ¶·¸¹º»¼½¾¿\x01\x02\x03\ufffd\ufffd\ufffd"
        report_bad = inspect_text_quality(bad_ocr, threshold=0.80)
        self.assertFalse(report_bad.is_valid)
        with self.assertRaisesRegex(DocumentQualityError, "该文档质量不达标，请检查后重新上传"):
            validate_text_quality(bad_ocr, threshold=0.80)

    def test_disabled_precheck_allows_bypass(self):
        bad_text = "\ufffd\ufffd\ufffd\ufffd\ufffd"
        report = validate_text_quality(bad_text, threshold=0.80, enabled=False)
        self.assertTrue(report.is_valid)

    def test_threshold_boundary_behavior(self):
        # 构造有效字符恰好 80% 的文本：8个中文，2个替换符
        text_80 = "心理健康支持指南\ufffd\ufffd"
        report = inspect_text_quality(text_80, threshold=0.80)
        self.assertEqual(report.valid_ratio, 0.8)
        self.assertTrue(report.is_valid)

        # 构造有效字符 70% 的文本：7个中文，3个替换符（共10字）
        text_70 = "心理健康支持帮\ufffd\ufffd\ufffd"
        report_70 = inspect_text_quality(text_70, threshold=0.80)
        self.assertEqual(report_70.valid_ratio, 0.7)
        self.assertFalse(report_70.is_valid)


class IntegrationQualityTests(unittest.TestCase):
    def setUp(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.models.entities import Base
        from app.services.knowledge import KnowledgeService

        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.settings = Settings(
            _env_file=None,
            knowledge_vector_enabled=False,
            knowledge_backend="chroma_bm25",
            knowledge_retrieval_mode="upgraded",
            knowledge_quality_precheck_enabled=True,
            knowledge_quality_threshold=0.80,
        )
        self.service = KnowledgeService(self.db, self.settings)

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def test_convert_document_rejects_garbled_metadata_json(self):
        from app.services.document_conversion import convert_document

        garbled_payload = json.dumps({
            "source": "bad.pdf",
            "markdown": "\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd (cid:99) bad text",
            "content_hash": "a" * 64,
            "parser": "docling",
            "pages": [],
        }).encode("utf-8")

        with self.assertRaisesRegex(DocumentQualityError, "该文档质量不达标，请检查后重新上传"):
            convert_document("bad.metadata.json", garbled_payload)

    def test_knowledge_ingest_rejects_garbled_content(self):
        garbled_text = "# 标题\n\n\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd"
        with self.assertRaisesRegex(DocumentQualityError, "该文档质量不达标，请检查后重新上传"):
            self.service.ingest("corrupted.md", garbled_text)

    def test_knowledge_ingest_accepts_clean_content(self):
        clean_text = "# 正常心理支持\n\n这是正常可读的心理健康辅导资料正文。"
        count = self.service.ingest("clean.md", clean_text)
        self.assertGreater(count, 0)

    def test_api_upload_and_preview_rejects_poor_quality_documents(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from sqlalchemy.pool import StaticPool
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.api import routes

        engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        from app.models.entities import Base
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            app = FastAPI()
            app.include_router(routes.router)
            app.dependency_overrides[routes.get_db] = lambda: db
            app.dependency_overrides[routes.require_admin] = lambda: object()
            with patch.object(routes, 'get_settings', return_value=self.settings):
                with TestClient(app) as client:
                    # 1. 尝试导入有效字符率极低的乱码元数据文档
                    bad_payload = json.dumps({
                        "source": "bad.pdf",
                        "markdown": "\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd (cid:99) bad text",
                        "content_hash": "a" * 64,
                        "parser": "docling",
                        "pages": [],
                    }).encode("utf-8")
                    resp = client.post(
                        "/api/admin/knowledge/file",
                        files={"file": ("bad.metadata.json", bad_payload, "application/json")},
                    )
                    self.assertEqual(resp.status_code, 422)
                    self.assertEqual(resp.json()["detail"], "该文档质量不达标，请检查后重新上传")

                    # 2. 尝试预览乱码元数据文档
                    preview_resp = client.post(
                        "/api/admin/knowledge/preview",
                        files={"file": ("bad.metadata.json", bad_payload, "application/json")},
                    )
                    self.assertEqual(preview_resp.status_code, 422)
                    self.assertEqual(preview_resp.json()["detail"], "该文档质量不达标，请检查后重新上传")
        engine.dispose()
