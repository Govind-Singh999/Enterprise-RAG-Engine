import os
from pathlib import Path
import pytest
from rag import load


def test_non_regular_directory_ignored(tmp_path):
    (tmp_path / 'directory.txt').mkdir()
    (tmp_path / 'valid.txt').write_text('Audit retention policy', encoding='utf-8')
    assert [c.source for c in load(tmp_path)] == ['valid.txt']


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='POSIX special file')
def test_fifo_never_opened(tmp_path, monkeypatch):
    fifo = tmp_path / 'pipe.txt'
    os.mkfifo(fifo)
    (tmp_path / 'valid.txt').write_text('Audit retention policy', encoding='utf-8')
    original = Path.read_text
    def guarded(path, *args, **kwargs):
        assert path != fifo, 'Named pipe must not be opened as a document'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', guarded)
    assert [c.source for c in load(tmp_path)] == ['valid.txt']
