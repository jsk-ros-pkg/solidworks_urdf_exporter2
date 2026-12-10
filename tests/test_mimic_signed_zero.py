"""The joints.yaml template writes a zero of a mimic as 0, never -0.

A row read the other way round (another ``base:``) has its follower's mimic
negated (``model._negated_mimic``), which turns a zero coefficient of the
poly into -0.0.  The same coupling must be written the same way whichever
way the build walked the rows.
"""
import re

from test_loop_mimic import _parallelogram

from sw2robot.exporter import jointcfg
from sw2robot.exporter.model import _negated_mimic, build_model


def test_negated_mimic_zeros_are_written_as_zero(tmp_path):
    model = build_model(_parallelogram())
    follower = next(j for j in model.joints if j.mimic)
    # a parallelogram's coupling: q_f = q_m, no offset; the follower's own
    # value turned negates every term
    follower.mimic.update(multiplier=1.0, offset=0.0,
                          poly=[0.0, 0.0, 1.0, 0.0])
    follower.mimic = _negated_mimic(follower.mimic, follower=False)
    assert str(follower.mimic["offset"]) == "-0.0"
    assert [str(c) for c in follower.mimic["poly"]] == \
        ["-0.0", "-0.0", "-1.0", "-0.0"]

    tmpl = tmp_path / "j.yaml"
    jointcfg.write_template(model, str(tmpl))
    text = tmpl.read_text(encoding="utf-8")
    assert "poly:" in text
    assert not re.search(r"(?<![\w.])-0(?:\.0*)?(?![\d.e])", text), text
