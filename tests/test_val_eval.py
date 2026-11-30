from sundial.train.val_eval import seed_of, val_rows


def test_validation_prompts_and_seeds_are_fixed():
    d, n = val_rows(), val_rows(nodir=True)
    assert len(d) == 192 and len(n) == 48
    assert all(r["direction"] in ("left", "right") for r in d) and not any(r.get("direction") for r in n)
    assert [seed_of(r) for r in d] == list(range(1000, 1192))
    assert [seed_of(r) for r in n] == list(range(2000, 2048))
    assert len({r["id"] for r in d + n}) == 240


def test_test_set_prompts_and_seeds_match_the_baselines():
    from sundial.train.val_eval import test_rows
    d, n = test_rows(), test_rows(nodir=True)
    assert len(d) == 1536 and len(n) == 384          # 768 + 192 prompts x seeds 1000, 1001
    assert {seed_of(r) for r in d + n} == {1000, 1001}
    assert all(r["direction"] in ("left", "right") for r in d) and not any(r.get("direction") for r in n)
    assert len({r["id"] for r in d + n}) == 1920
