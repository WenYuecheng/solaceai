"""Offline import safety and activation transaction checks; no model API calls."""

import json
import zipfile
from pathlib import Path

import pytest
from scripts import import_knowledge as importer


def docx(tmp_path, xml):
    path = tmp_path / "input.docx"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return path


@pytest.mark.parametrize(
    "declaration", [b"<!DOCTYPE document>", b'<!ENTITY unsafe "value">']
)
def test_rejects_xml_declarations(tmp_path, declaration):
    path = docx(tmp_path, declaration + b"<document/>")
    with pytest.raises(ValueError, match="entities are prohibited"):
        importer.extract(path)


def test_rejects_oversized_xml_before_parsing(tmp_path):
    path = docx(tmp_path, b" " * 20_000_001)
    with pytest.raises(ValueError, match="exceeds extraction limit"):
        importer.extract(path)


def test_extracts_paragraph_ids_without_losing_runs(tmp_path):
    path = docx(
        tmp_path,
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>world</w:t></w:r></w:p></w:body></w:document>',
    )
    assert importer.extract(path) == [{"id": "p00001", "text": "Hello world"}]


@pytest.fixture
def activation(tmp_path, monkeypatch):
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    private = tmp_path / ".deploy-private/knowledge-import"
    monkeypatch.setattr(importer, "PRIVATE", private)
    archive = tmp_path / "archive/knowledge-import/test-run"
    staging = private / "ready"
    current = tmp_path / "packages/core/app/knowledge"
    for directory in (archive, staging, current):
        directory.mkdir(parents=True)
    (current / "old.md").write_text("old corpus")
    importer.save(current / "sources.json", {"old.md": {"title": "old"}})
    (staging / "student-support-01.md").write_text("reviewed content\n")
    importer.save(staging / "sources.json", {"student-support-01.md": {"title": "new"}})
    importer.save(
        archive / "manifest.json", {"chapters": [{"chapter": 1, "status": "approved"}]}
    )
    importer.save(
        private / "chapter-01.json",
        {
            "status": "approved",
            "review": {"pass": True},
            "markdown": "reviewed content",
        },
    )
    importer.save(
        private / "pending-activation.json",
        {"archive": str(archive), "staging": str(staging)},
    )
    return private, archive, staging, current


def assert_old_preserved(current):
    assert (current / "old.md").read_text() == "old corpus"
    assert json.loads((current / "sources.json").read_text()) == {
        "old.md": {"title": "old"}
    }
    assert not (current / "student-support-01.md").exists()


@pytest.mark.parametrize("status,passed", [("pending", True), ("approved", False)])
def test_rejects_unapproved_snapshot(activation, status, passed):
    private, archive, staging, current = activation
    importer.save(
        private / "chapter-01.json",
        {"status": status, "review": {"pass": passed}, "markdown": "reviewed content"},
    )
    with pytest.raises(ValueError, match="not approved"):
        importer.activate_pending()
    assert_old_preserved(current)
    assert not (archive / "previous").exists()


def test_rejects_modified_reviewed_content(activation):
    private, archive, staging, current = activation
    (staging / "student-support-01.md").write_text("changed content\n")
    with pytest.raises(ValueError, match="content changed"):
        importer.activate_pending()
    assert_old_preserved(current)
    assert not (archive / "previous").exists()


def test_rejects_extra_unreviewed_document(activation):
    private, archive, staging, current = activation
    (staging / "unreviewed.md").write_text("extra")
    with pytest.raises(ValueError, match="file count changed"):
        importer.activate_pending()
    assert_old_preserved(current)


def test_rejects_pending_path_escape(activation, tmp_path):
    private, archive, staging, current = activation
    importer.save(
        private / "pending-activation.json",
        {"archive": str(tmp_path.parent / "escape"), "staging": str(staging)},
    )
    with pytest.raises(ValueError, match="Invalid pending activation paths"):
        importer.activate_pending()
    assert_old_preserved(current)


def test_failed_copy_restores_old_corpus_and_source_metadata(activation, monkeypatch):
    private, archive, staging, current = activation
    original_copy = importer.shutil.copytree

    def fail_replacement(source, destination, *args, **kwargs):
        if Path(source) == staging:
            Path(destination).mkdir()
            (Path(destination) / "partial.md").write_text("partial")
            raise OSError("simulated replacement failure")
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(importer.shutil, "copytree", fail_replacement)
    with pytest.raises(OSError, match="simulated replacement failure"):
        importer.activate_pending()
    assert_old_preserved(current)
    assert not (current / "partial.md").exists()
    assert_old_preserved(archive / "previous")
    assert not json.loads((archive / "manifest.json").read_text()).get("activated")


def test_success_keeps_old_archive_and_refuses_second_activation(activation):
    private, archive, staging, current = activation
    importer.activate_pending()
    assert (current / "student-support-01.md").read_text() == "reviewed content\n"
    assert_old_preserved(archive / "previous")
    assert json.loads((archive / "manifest.json").read_text())["activated"] is True
    with pytest.raises(ValueError, match="already activated"):
        importer.activate_pending()
    assert (current / "student-support-01.md").read_text() == "reviewed content\n"


def test_rejects_empty_review_manifest(activation):
    private, archive, staging, current = activation
    (staging / "student-support-01.md").unlink()
    importer.save(archive / "manifest.json", {"chapters": []})
    with pytest.raises(ValueError, match="No approved"):
        importer.activate_pending()
    assert_old_preserved(current)
    assert not (archive / "previous").exists()
