import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from app.core.config import Settings


def test_offline_upload_uses_isolated_docling_and_preserves_original_name(tmp_path):
    from app.services.document_conversion import convert_document
    import hashlib
    settings=Settings(_env_file=None,runtime_profile='offline',document_converter_python='/env/bin/python')
    def run(command,**kwargs):
        assert command[0]=='/env/bin/python'
        assert '--isolated' in command
        assert Path(command[3]).name=='paper.pdf'
        assert Path(command[3]).read_bytes()==b'pdf bytes'
        assert kwargs['timeout']>=120
        target=Path(command[command.index('--output')+1]).with_suffix('.metadata.json')
        target.write_text(json.dumps(dict(source='paper.pdf',markdown='# Paper\n\nUseful findings.',content_hash=hashlib.sha256(b'pdf bytes').hexdigest(),parser='docling',parser_version='unified-v1',pages={},structured_chunks=[])))
        return SimpleNamespace(returncode=0)
    with patch('app.core.config.get_settings',return_value=settings),patch('subprocess.run',side_effect=run):
        result=convert_document('../paper.pdf',b'pdf bytes')
    assert result.source=='paper.pdf' and result.parser=='docling'


def test_missing_isolated_environment_reports_correct_setup_path():
    from app.services.document_conversion import convert_document
    settings=Settings(_env_file=None,runtime_profile='offline',document_converter_python='/missing/python')
    import pytest
    with patch('app.core.config.get_settings',return_value=settings),patch('subprocess.run',side_effect=FileNotFoundError):
        with pytest.raises(ValueError,match='deploy/requirements/requirements-documents.txt'):
            convert_document('paper.pdf',b'pdf')
