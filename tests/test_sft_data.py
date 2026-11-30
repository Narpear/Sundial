from sundial.train.sft_data import clear_offset, light_side, mirrored, relabel


def pair(obj_x, sh_x, score=0.9, area=0.01, w=100):
    return {"obj_bbox": [obj_x - w // 2, 0, obj_x + w // 2 - 1, 10], "obj_centre": [obj_x, 5], "sh_centre": [sh_x, 9],
            "obj_score": score, "sh_score": score, "sh_area": area}


ROW = {"id": "train-train_single-0001", "prompt": "a cup on a rug, the sun shining from the left", "direction": "left"}


def test_clear_offset_needs_a_clear_lean():
    assert clear_offset([pair(200, 250)], None, 512) == 0.5     # half an object width to the right
    assert clear_offset([pair(200, 210)], None, 512) is None     # under the object: no side
    assert clear_offset([pair(200, 250, score=0.1)], None, 512) is None   # SSIS not confident
    assert clear_offset([], None, 512) is None


def test_clear_offset_two_shadows_must_agree():
    assert clear_offset([pair(100, 150), pair(300, 350)], None, 512) == 0.5
    assert clear_offset([pair(100, 150), pair(300, 250)], None, 512) is None


def test_clear_offset_uses_mirror_when_original_has_no_pair():
    # in the flipped image (width 512) the object is at 312 and the shadow at 262 -> left there, right here
    assert clear_offset([], [pair(312, 262)], 512) > 0.3


def test_relabel_keeps_correct_and_swaps_wrong():
    assert light_side(0.5) == "left" and light_side(-0.5) == "right"
    ok = relabel(ROW, 0.5)              # shadow right = light from the left = what was asked
    assert ok["prompt"] == ROW["prompt"] and ok["direction"] == "left" and not ok["relabelled"]
    sw = relabel(ROW, -0.5)             # shadow left = light from the right
    assert sw["prompt"].endswith("from the right") and sw["direction"] == "right" and sw["relabelled"]
    assert sw["source_id"] == ROW["id"]


def test_mirrored_swaps_back():
    ex = relabel(ROW, 0.5)
    m = mirrored(ex)
    assert m["direction"] == "right" and m["prompt"].endswith("from the right") and m["mirrored"]
