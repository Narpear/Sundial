"""scripts/evaluation/verifier_kappa.py on a small made-up set."""
import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts/evaluation/verifier_kappa.py"
_spec = importlib.util.spec_from_file_location("verifier_kappa", _p)
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)


def pair(dx):
    return dict(obj_score=0.9, sh_score=0.9, obj_bbox=[0, 0, 99, 99], obj_centre=[50, 50], sh_centre=[50 + dx, 100], sh_area=1)


def test_light_is_opposite_the_shadow_and_small_offsets_are_other():
    assert [K.ssis_label((p, None, None)) for p in ([pair(80)], [pair(-80)], [pair(5)], [])] == ["left", "right", "other", "other"]


def test_label_uses_the_mirror_retry():
    assert K.ssis_label(([], [pair(-80)], 100)) == "left"  # shadow left in the mirror -> right in the image


def test_report_covers_prompts_with_and_without_a_direction():
    dx = {"left": 80, "right": -80, "none": 0}
    finals = [dict(source_image_id=f"{l}{i}", final_label=l, direction=None if l == "none" else l, labels={"p": l, "q": l})
              for l in dx for i in range(3)]
    text = K.report("toy", finals, {r["source_image_id"]: ([pair(dx[r["final_label"]])], None, None) for r in finals})
    assert "| **SSIS vs final label** | 9 | **1.00**" in text
    assert "with a direction | 6 | 1.00" in text and "without a direction | 3 | 1.00" in text and "| p vs q | 9 | 1.00" in text
