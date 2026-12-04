"""All document layouts use the project's deterministic structural chunker."""
import sys
from app.core.config import Settings
from app.services.chunking import docling_chunks


def document():
    return {
        'schema_name':'DoclingDocument',
        'body':{'children':[{'$ref':'#/texts/0'}, {'$ref':'#/texts/1'}, {'$ref':'#/tables/0'}]},
        'texts':[
            {'label':'section_header','level':1,'text':'情绪管理'},
            {'label':'text','text':'考试压力很大。' * 15,'prov':[{'page_no':2}]},
            {'label':'caption','text':'表一：支持方式'}],
        'tables':[{'label':'table','prov':[{'page_no':3}], 'captions':[{'$ref':'#/texts/2'}],
            'data':{'table_cells':[
                {'text':'类型','start_row_offset_idx':0,'start_col_offset_idx':0},
                {'text':'建议','start_row_offset_idx':0,'start_col_offset_idx':1},
                {'text':'焦虑','start_row_offset_idx':1,'start_col_offset_idx':0},
                {'text':'规律作息','start_row_offset_idx':1,'start_col_offset_idx':1}]}}]}


def test_layout_uses_native_chunks_without_tokenizer_or_docling_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules,'docling_core',None)
    monkeypatch.setitem(sys.modules,'transformers',None)
    settings=Settings(_env_file=None, knowledge_chunk_size=40,knowledge_chunk_overlap=8,
                      knowledge_parent_chunk_size=80, local_bge_model_path='/missing/model')
    chunks=docling_chunks(document(),'guide.pdf',settings)
    assert chunks
    assert all(len(chunk.content)<=40 for chunk in chunks)
    assert all(chunk.section_path==('情绪管理',) for chunk in chunks)
    assert {chunk.page for chunk in chunks}=={2,3}
    tables=[chunk for chunk in chunks if 'table' in chunk.element_types]
    assert tables and all(chunk.captions==('表一：支持方式',) for chunk in tables)
    assert any('规律作息' in chunk.parent_content for chunk in tables)
    assert len({chunk.document_version for chunk in chunks})==1
    assert chunks==docling_chunks(document(),'guide.pdf',settings)


def test_cyclic_layout_references_are_bounded_and_headers_are_not_indexed():
    payload=document()
    payload['groups']=[{'children':[{'$ref':'#/groups/0'},{'$ref':'#/texts/1'}]}]
    payload['body']['children']=[{'$ref':'#/groups/0'},{'$ref':'#/texts/3'}]
    payload['texts'].append({'label':'page_header','text':'不应进入正文'})
    chunks=docling_chunks(payload,'a.pdf',Settings(_env_file=None))
    assert chunks and not any('不应进入正文' in x.content for x in chunks)


def test_non_layout_payload_still_falls_back_to_native_markdown():
    assert docling_chunks({'pages':[]},'a.md',Settings(_env_file=None)) is None
