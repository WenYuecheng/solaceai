import unittest
from types import SimpleNamespace

class IntegrationTests(unittest.TestCase):
    def test_docx_uses_unified_docling(self):
        from app.services.document_conversion import convert_document, ConvertedDocument
        from unittest.mock import patch
        result = ConvertedDocument('guide.docx', '考试压力', 'a'*64, 'docling', 'unified-v1', {})
        with patch('app.services.document_conversion.convert_with_docling', return_value=result) as convert:
            self.assertIs(convert_document('guide.docx', b'word'), result)
            convert.assert_called_once_with('guide.docx', b'word', ocr=True)

    def test_converted_sidecar_preserves_original_source(self):
        import json
        from app.services.document_conversion import convert_document
        result=convert_document('paper.metadata.json',json.dumps({'source':'paper.pdf','markdown':'## 第1页\n\n压力支持','content_hash':'a'*64,'parser':'docling','pages':{'texts':[]}}).encode())
        self.assertEqual(result.source,'paper.pdf')
        self.assertEqual(result.parser,'docling')
        self.assertEqual(result.pages,{'texts':[]})

    def test_all_pdfs_use_docling_even_when_ocr_flag_is_false(self):
        from app.services.document_conversion import convert_document, ConvertedDocument
        from unittest.mock import patch
        result = ConvertedDocument('paper.PDF', 'OCR文字', 'a'*64, 'docling', '2', [])
        with patch('app.services.document_conversion.convert_with_docling', return_value=result) as convert:
            self.assertIs(convert_document('../paper.PDF', b'%PDF', allow_ocr=False), result)
            convert.assert_called_once_with('paper.PDF', b'%PDF', ocr=True)

    def test_pdf_conversion_failure_does_not_fall_back_to_native_text(self):
        from app.services.document_conversion import convert_document
        from unittest.mock import patch
        with patch('app.services.document_conversion.convert_with_docling', side_effect=ValueError('OCR unavailable')):
            with self.assertRaisesRegex(ValueError, 'OCR unavailable'):
                convert_document('paper.pdf', b'%PDF')

    def test_retriever_returns_real_nodes(self):
        from app.services.retrieval import LaneRetriever, CandidatePostprocessor
        from app.services.knowledge import SearchResult
        from llama_index.core.schema import QueryBundle, NodeWithScore
        retriever=LaneRetriever(lambda q,k:[SearchResult(1,'a.md','焦虑支持',.8)],20,lambda item:{'parent_id':'p'})
        nodes=retriever.retrieve('焦虑')
        self.assertIsInstance(nodes[0],NodeWithScore)
        self.assertEqual(nodes[0].node.metadata['chunk_id'],1)
        processed=CandidatePostprocessor().postprocess_nodes(nodes,query_bundle=QueryBundle('焦虑'))
        self.assertEqual(processed[0].node.text,'焦虑支持')

class IngestionTests(unittest.TestCase):
    def setUp(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.models.entities import Base
        from app.core.config import Settings
        from app.services.knowledge import KnowledgeService
        self.engine=create_engine('sqlite://')
        Base.metadata.create_all(self.engine)
        self.db=Session(self.engine)
        self.service=KnowledgeService(self.db,Settings(_env_file=None,knowledge_vector_enabled=False,knowledge_backend='chroma_bm25',knowledge_retrieval_mode='upgraded'))

    def tearDown(self): self.db.close(); self.engine.dispose()

    def test_duplicate_preserves_ids_and_version(self):
        self.service.ingest('a.md','# 焦虑\n\n考试紧张时练习呼吸。')
        ids=[r.id for r in self.service._all_chunks()]
        self.service.ingest('a.md','# 焦虑\n\n考试紧张时练习呼吸。')
        self.assertEqual(ids,[r.id for r in self.service._all_chunks()])
        self.assertEqual(len(self.service.documents()),1)

    def test_failed_embedding_preserves_old_content(self):
        from unittest.mock import Mock
        self.service.ingest('a.md','原有内容。')
        self.service.vector_store=SimpleNamespace(can_embed=True,embed_texts=Mock(side_effect=RuntimeError('offline')))
        with self.assertRaises(RuntimeError): self.service.ingest('a.md','新的内容。')
        self.assertEqual(self.service._all_chunks()[0].content,'原有内容。')

    def test_failed_upsert_preserves_old_content(self):
        from unittest.mock import Mock
        self.service.ingest('a.md','原有内容。')
        self.service.vector_store=SimpleNamespace(can_embed=True,embed_texts=Mock(return_value=[[1.]]),upsert_chunks=Mock(side_effect=RuntimeError('offline')))
        with self.assertRaises(RuntimeError): self.service.ingest('a.md','新的内容。')
        self.assertEqual(self.service._all_chunks()[0].content,'原有内容。')

    def test_new_version_archives_previous_and_uses_new_ids(self):
        from app.models.entities import KnowledgeDocumentVersion
        self.service.ingest('a.md','第一版。')
        old=self.service._all_chunks()[0].id
        self.service.ingest('a.md','第二版。')
        self.assertNotEqual(old,self.service._all_chunks()[0].id)
        versions=self.db.query(KnowledgeDocumentVersion).order_by(KnowledgeDocumentVersion.id).all()
        self.assertEqual([r.status for r in versions],['ARCHIVED','ACTIVE'])
        self.assertIn('第一版',versions[0].metadata_json)

    def test_stale_vector_is_not_valid_evidence(self):
        from unittest.mock import Mock, patch
        self.service.vector_store=SimpleNamespace(can_embed=True,embed_texts=Mock(return_value=[[1.]]),query=Mock(return_value=[SimpleNamespace(chunk_id=999,source='bad',content='staging',score=1)]))
        with patch.object(self.service,'_ensure_vector_index'):
            self.assertEqual(self.service._retrieve_vector('q',4),[])


def test_direct_docling_pdf_forces_full_page_ocr(monkeypatch):
    import sys
    from unittest.mock import Mock
    from app.services.document_conversion import convert_with_docling
    options = SimpleNamespace(ocr_options=SimpleNamespace(mode='default'),
        layout_options=SimpleNamespace(engine_options=SimpleNamespace(compile_model=True)))
    pipeline = Mock(return_value=options)
    document = SimpleNamespace(export_to_markdown=lambda: 'OCR文字', export_to_dict=lambda: {'pages': []})
    converter = Mock(return_value=SimpleNamespace(convert=lambda stream, **kw: SimpleNamespace(document=document)))
    modules = {
        'docling': SimpleNamespace(),
        'docling.document_converter': SimpleNamespace(DocumentConverter=converter, PdfFormatOption=lambda **kw: kw),
        'docling.datamodel': SimpleNamespace(),
        'docling.datamodel.object_detection_engine_options': SimpleNamespace(TransformersObjectDetectionEngineOptions=lambda **kw: SimpleNamespace(**kw)),
        'docling.datamodel.base_models': SimpleNamespace(
            InputFormat=SimpleNamespace(**{name: name.lower() for name in ['PDF', 'DOCX', 'PPTX', 'XLSX', 'MD', 'HTML', 'CSV', 'IMAGE']}),
            DocumentStream=lambda **kw: SimpleNamespace(**kw)),
        'docling.datamodel.pipeline_options': SimpleNamespace(PdfPipelineOptions=pipeline,
            AcceleratorOptions=lambda **kw: kw, AcceleratorDevice=SimpleNamespace(CPU='cpu'),
            OcrMode=SimpleNamespace(FULL_PAGE='full_page')),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    from app.services.document_conversion import _get_converter
    _get_converter.cache_clear()
    result = convert_with_docling('paper.pdf', b'%PDF', ocr=False)
    _get_converter.cache_clear()
    assert pipeline.call_args.kwargs['do_ocr'] is True
    assert options.ocr_options.mode == 'full_page'
    assert options.layout_options.engine_options.compile_model is False
    assert result.parser == 'docling'
    assert result.markdown == 'OCR文字'


def test_pdf_cli_native_option_cannot_bypass_ocr(monkeypatch, tmp_path):
    import sys
    from unittest.mock import Mock
    from app.services import document_conversion as conversion
    source = tmp_path/'paper.pdf'; source.write_bytes(b'%PDF')
    result = conversion.ConvertedDocument(source.name, 'OCR文字', 'a'*64, 'docling', '2', [])
    converter = Mock(return_value=result)
    monkeypatch.setattr(conversion, 'convert_with_docling', converter)
    monkeypatch.setattr(sys, 'argv', ['convert', str(source), '--output', str(tmp_path/'out.md'), '--parser', 'native'])
    conversion.main()
    converter.assert_called_once_with('paper.pdf', b'%PDF', ocr=True)
