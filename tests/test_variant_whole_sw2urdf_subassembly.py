"""A sub-assembly an SW2URDF link holds whole stays one link in a variant,
but is still the variant's collapsed link: its frame, axis, type and limits
are offered, and settings saved under the sub-assembly's own link name (as
earlier variants were) apply to it, as do settings under the SW2URDF
link's name."""
import pytest
from test_sw2urdf_nested_links import _graph, _link

from sw2robot.exporter.variant import VariantError, build_variant


def _arm_graph():
    """``module-1`` held whole by the SW2URDF link ``arm``."""
    return _graph(_link("base_link", ["base-1@assembly"], children=[
        _link("arm", ["module-1@assembly"],
              joint=("arm_joint", "revolute", "rotor_axis", None)),
        _link("plate", ["blocks-1@assembly"],
              joint=("plate_joint", "fixed", None, None)),
    ]))


def _config(links=None):
    return {"sw2urdf_config": "require",
            "variants": {"v": {"links": links or {}}}}


LIMITS = {"joint": {"type": "revolute", "lower": -1.0, "upper": 1.0}}


def test_whole_subassembly_is_the_collapsed_link():
    _model, plan = build_variant(_arm_graph(), _config(), "v")
    assert plan.groups["arm"]["subassembly"] == "module-1"
    assert plan.groups["arm"]["members"] == ["arm"]
    assert plan.groups["plate"]["subassembly"] == "blocks-1"


@pytest.mark.parametrize("key", ["arm", "module_1"])
def test_limits_saved_under_either_name_build(key):
    model, plan = build_variant(_arm_graph(), _config({key: LIMITS}), "v")
    assert plan.ok, plan.errors()
    j = next(j for j in model.joints if j.child == "arm")
    assert (j.lower, j.upper) == (-1.0, 1.0)


def test_settings_under_both_names_are_an_issue():
    with pytest.raises(VariantError, match="settings for both"):
        build_variant(_arm_graph(),
                      _config({"arm": LIMITS, "module_1": LIMITS}), "v")


def test_the_editor_lists_them_as_collapsed():
    """The panel says "No sub-assemblies are collapsed" when the list is
    empty, whatever fields it shows above."""
    import yaml

    from sw2robot.editor.server.variants import _variant_preview

    out = _variant_preview(_arm_graph(), yaml.safe_dump(_config()), "v")
    rows = {r["name"]: r for r in out["payload"]["collapsed_subassemblies"]}
    assert {n: r["link_name"] for n, r in rows.items()} == {
        "module-1": "arm", "blocks-1": "plate"}
    assert rows["module-1"]["member_links"] == ["arm"]
