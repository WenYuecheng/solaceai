from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import mysql,sqlite
from app.models.entities import KnowledgeDocumentVersion


def test_docling_metadata_exceeds_mysql_text_and_requires_longtext():
    ddl=str(CreateTable(KnowledgeDocumentVersion.__table__).compile(dialect=mysql.dialect()))
    assert 'metadata_json LONGTEXT' in ddl
    assert 'LONGTEXT' not in str(CreateTable(KnowledgeDocumentVersion.__table__).compile(dialect=sqlite.dialect()))
