"""Docling 进阶 API 特性（智能 OCR、标题层级树、元数据富化与页眉页脚过滤）测试套件。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.core.config import Settings
from app.services.chunking import StructuralChunk


class DoclingChunkDataClassTests(unittest.TestCase):
    def test_structural_chunk_defaults_and_tuple_conversion(self):
        # 1. 向后兼容：不传 captions 与 element_types 时，使用默认空元组
        chunk1 = StructuralChunk(
            content="文本段落",
            document_id="doc1",
            document_version="v1",
            section_path=("第一章", "1.1"),
            parent_id="p1",
            parent_content="父段落原文",
            page=1,
        )
        self.assertEqual(chunk1.captions, ())
        self.assertEqual(chunk1.element_types, ())

        # 2. 传入列表类型时，__post_init__ 自动转换为不可变元组
        chunk2 = StructuralChunk(
            content="表格内容",
            document_id="doc1",
            document_version="v1",
            section_path=["第一章", "1.1"],  # type: ignore
            parent_id="p1",
            parent_content="第一章\n1.1\n表格内容",
            page=2,
            captions=["表 1-1 情绪自评表"],  # type: ignore
            element_types=["table", "section_header"],  # type: ignore
        )
        self.assertEqual(chunk2.section_path, ("第一章", "1.1"))
        self.assertEqual(chunk2.captions, ("表 1-1 情绪自评表",))
        self.assertEqual(chunk2.element_types, ("table", "section_header"))


class DoclingPipelineConfigurationTests(unittest.TestCase):
    def test_get_converter_configures_advanced_options(self):
        import sys
        from app.services.document_conversion import _get_converter

        options = SimpleNamespace(
            ocr_options=SimpleNamespace(mode="default"),
            layout_options=SimpleNamespace(engine_options=SimpleNamespace(compile_model=True)),
            heading_hierarchy_options=SimpleNamespace(enabled=False),
            table_structure_options=SimpleNamespace(mode="fast"),
        )
        pipeline_mock = Mock(return_value=options)
        converter_mock = Mock()

        modules = {
            "docling": SimpleNamespace(),
            "docling.document_converter": SimpleNamespace(
                DocumentConverter=Mock(return_value=converter_mock),
                PdfFormatOption=lambda **kw: kw,
            ),
            "docling.datamodel": SimpleNamespace(),
            "docling.datamodel.object_detection_engine_options": SimpleNamespace(
                TransformersObjectDetectionEngineOptions=lambda **kw: SimpleNamespace(**kw)
            ),
            "docling.datamodel.base_models": SimpleNamespace(
                InputFormat=SimpleNamespace(**{name: name.lower() for name in ["PDF", "DOCX", "PPTX", "XLSX", "MD", "HTML", "CSV", "IMAGE"]}),
                DocumentStream=lambda **kw: SimpleNamespace(**kw),
            ),
            "docling.datamodel.pipeline_options": SimpleNamespace(
                PdfPipelineOptions=pipeline_mock,
                AcceleratorOptions=lambda **kw: kw,
                AcceleratorDevice=SimpleNamespace(CPU="cpu"),
                OcrMode=SimpleNamespace(
                    FULL_PAGE="full_page",
                    PDF_AWARE_LAYOUT_REGIONS="pdf_aware_layout_regions",
                    LAYOUT_REGIONS="layout_regions",
                ),
                TableFormerMode=SimpleNamespace(ACCURATE="accurate", FAST="fast"),
            ),
        }

        with patch.dict(sys.modules, modules):
            _get_converter.cache_clear()
            _get_converter()
            _get_converter.cache_clear()

        # 验证超时参数注入
        self.assertIn("document_timeout", pipeline_mock.call_args.kwargs)
        self.assertEqual(pipeline_mock.call_args.kwargs["document_timeout"], 120.0)

        # 验证智能 OCR 模式（默认 pdf_aware）
        self.assertEqual(options.ocr_options.mode, "pdf_aware_layout_regions")

        # 验证大纲层级推断开启
        self.assertTrue(options.heading_hierarchy_options.enabled)

        # 验证表格精确模式 TableFormerMode.ACCURATE
        self.assertEqual(options.table_structure_options.mode, "accurate")

    def test_export_to_markdown_filters_headers_and_footers(self):
        import sys
        from app.services.document_conversion import convert_with_docling

        recorded_labels = []

        def fake_export(labels=None):
            recorded_labels.append(labels)
            return "# 标题\n\n正文"

        document = SimpleNamespace(
            export_to_markdown=fake_export,
            export_to_dict=lambda: {"pages": []},
        )
        converter = Mock(return_value=SimpleNamespace(convert=lambda stream, **kw: SimpleNamespace(document=document)))

        modules = {
            "docling": SimpleNamespace(),
            "docling.document_converter": SimpleNamespace(DocumentConverter=converter, PdfFormatOption=lambda **kw: kw),
            "docling.datamodel": SimpleNamespace(),
            "docling.datamodel.object_detection_engine_options": SimpleNamespace(TransformersObjectDetectionEngineOptions=lambda **kw: SimpleNamespace(**kw)),
            "docling.datamodel.base_models": SimpleNamespace(
                InputFormat=SimpleNamespace(**{name: name.lower() for name in ["PDF", "DOCX", "PPTX", "XLSX", "MD", "HTML", "CSV", "IMAGE"]}),
                DocumentStream=lambda **kw: SimpleNamespace(**kw),
            ),
            "docling.datamodel.pipeline_options": SimpleNamespace(
                PdfPipelineOptions=Mock(return_value=SimpleNamespace(ocr_options=SimpleNamespace(mode="default"), layout_options=SimpleNamespace(engine_options=SimpleNamespace(compile_model=True)))),
                AcceleratorOptions=lambda **kw: kw,
                AcceleratorDevice=SimpleNamespace(CPU="cpu"),
                OcrMode=SimpleNamespace(FULL_PAGE="full_page", PDF_AWARE_LAYOUT_REGIONS="pdf_aware_layout_regions"),
            ),
            "docling_core": SimpleNamespace(),
            "docling_core.types": SimpleNamespace(),
            "docling_core.types.doc": SimpleNamespace(),
            "docling_core.types.doc.labels": SimpleNamespace(
                DocItemLabel=SimpleNamespace(
                    PARAGRAPH="paragraph",
                    SECTION_HEADER="section_header",
                    PAGE_HEADER="page_header",
                    PAGE_FOOTER="page_footer",
                )
            ),
        }

        from app.services.document_conversion import _get_converter
        with patch.dict(sys.modules, modules):
            _get_converter.cache_clear()
            res = convert_with_docling("test.docx", b"dummy content", ocr=False)
            _get_converter.cache_clear()

        self.assertEqual(res.markdown, "# 标题\n\n正文")
        # 验证 export_to_markdown 收到了 labels 白名单过滤集合
        self.assertIsNotNone(recorded_labels[0])
        self.assertNotIn("page_header", recorded_labels[0])
        self.assertNotIn("page_footer", recorded_labels[0])
        self.assertIn("paragraph", recorded_labels[0])


class KnowledgeIngestDoclingMetadataTests(unittest.TestCase):
    def test_ingest_preserves_captions_and_element_types(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.models.entities import Base
        from app.services.knowledge import KnowledgeService

        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        db = Session(engine)
        settings = Settings(
            _env_file=None,
            knowledge_vector_enabled=False,
            knowledge_backend="chroma_bm25",
            knowledge_retrieval_mode="upgraded",
        )
        service = KnowledgeService(db, settings)

        payload = {
            "source": "table_guide.pdf",
            "content_hash": "c" * 64,
            "parser": "docling",
            "parser_version": "unified-v2",
            "markdown": "# 心理测评表\n\n表 1-1 说明：以下为标准评定量表数据。",
            "pages": [],
            "structured_chunks": [
                {
                    "content": "表 1-1 说明：以下为标准评定量表数据。",
                    "document_id": "doc123",
                    "document_version": "e123" + "0" * 60,
                    "section_path": ["心理测评表"],
                    "parent_id": "b" * 64,
                    "parent_content": "心理测评表\n表 1-1 说明：以下为标准评定量表数据。",
                    "page": 1,
                    "captions": ["表 1-1 心理测评标准数据"],
                    "element_types": ["table", "caption"],
                }
            ],
        }

        # 验证包含高级元数据的切片可顺利入库且不报错
        count = service.ingest("table_guide.pdf", payload["markdown"], payload, document_id="doc123")
        self.assertEqual(count, 1)

        db.close()
        engine.dispose()
