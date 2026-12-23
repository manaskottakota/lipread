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
