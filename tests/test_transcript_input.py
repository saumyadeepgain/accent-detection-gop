import pytest

from src.predict import read_transcripts


@pytest.mark.parametrize("line", ["clip.wav\t   ", "\thello"])
def test_blank_fields_are_rejected(tmp_path, line):
    path = tmp_path / "transcripts.tsv"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="both be present"):
        read_transcripts(str(path))


def test_normalized_path_collision_is_reported(tmp_path):
    path = tmp_path / "transcripts.tsv"
    path.write_text("clip.wav\thello\n./clip.wav\tworld\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2: duplicate transcript"):
        read_transcripts(str(path))
