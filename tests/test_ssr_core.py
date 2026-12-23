from lipread.ssr_core import OTHER, project, collapse, alignment, score

def test_project_preserves_oov_positions():
    assert project("The tricky, THE cat", {"the","cat"})==["the",OTHER,"the","cat"]

def test_ctc_collapse():
    assert collapse([0,2,2,0,2,1,1,0])==[2,2,1]

def test_alignment_and_unseen_core_penalty():
    assert alignment(["a","b"],["a"])[0]==1
    s=score([(["a","b","rare"],["a",OTHER,OTHER])],{"a","b"})
    assert s["core_word_recall"]==.5
    assert s["core_word_precision"]==1
    assert s["projected_wer"]==1/3
    assert s["core_macro_recall"]==.5

def test_relative_path_and_placeholder_rejection(tmp_path):
    from lipread.ssr import canonical_utterance, index_lip_paths, parse_transcripts
    for folder in ("a","b"):
        p=tmp_path/"proxies"/"lip"/folder/"same.mp4"
        p.parent.mkdir(parents=True)
        p.touch()
    assert set(index_lip_paths(tmp_path))=={"a/same","b/same"}
    assert canonical_utterance("a/same.pkl")=="a/same"
    labels=tmp_path/"text"
    labels.write_text("a/same.pkl _\nb/same.pkl _\n")
    try:
        parse_transcripts(labels)
    except ValueError as e:
        assert "2 missing/nonlexical labels" in str(e)
    else:
        raise AssertionError("placeholder labels must fail closed")
    labels.write_text("a/same.pkl A well-known word\n")
    assert parse_transcripts(labels,preserve_original=True)=={"a/same":"A well-known word"}
