"""Exercise the preview without a browser. verify_instance_color.mjs checks real Three.js."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "sw2robot/editor/web/capture-progress.js"

# Model Three's linear working space and the small DOM surface used by a visual.
PROBE = r"""
const source = require('fs').readFileSync(process.argv[1], 'utf8');
const code = source.match(/export (function applyGroupVisualColors\b[^]*?\n})/)[1];
const THREE = {
  Color: class {
    setRGB(...rgb) { this.rgb = rgb; return this; }
    convertSRGBToLinear() {
      this.rgb = this.rgb.map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
      return this;
    }
  },
  MeshLambertMaterial: class { constructor(opts) { Object.assign(this, opts); } },
};
const apply = require('vm').runInNewContext('(' + code + ')', { THREE, groupVisualMaterials: [] });
const rgba = process.argv[2];
const color = {getAttribute: () => rgba};
const local = {getAttribute: () => null, querySelector: () => color};
const node = {querySelector: () => rgba ? local : null};
const mesh = {isMesh: true, material: {embedded: true}};
const loaded = {traverse: fn => fn(mesh)};
const visual = {isURDFVisual: true, urdfNode: node, children: [loaded]};
apply({traverse: fn => fn(visual)});
console.log(JSON.stringify(mesh.material));
"""


def material(rgba):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    return json.loads(subprocess.check_output(
        [node, "-e", PROBE, str(MODULE), rgba], encoding="utf-8"))


@pytest.mark.parametrize(("rgba", "rgb", "opacity"), [
    pytest.param("0.172549 0.380392 0.72549 1", [44, 97, 185], 1, id="positive"),
    pytest.param("0.5 0 1 0.25", [128, 0, 255], 0.25, id="abnormal-alpha"),
    pytest.param("-1 0.5 1e30 2", [0, 128, 255], 1, id="abnormal-range"),
    pytest.param("0 0 0 -1", [0, 0, 0], 0, id="abnormal-negative-alpha"),
])
def test_preview_color(rgba, rgb, opacity):
    result = material(rgba)
    linear = result["color"]["rgb"]
    assert all(0 <= v <= 1 for v in linear)
    srgb = [12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055 for v in linear]
    assert srgb == pytest.approx([v / 255 for v in rgb], abs=1 / 255)
    assert result["opacity"] == opacity
    assert result["transparent"] == (opacity < 1)
    assert result["depthWrite"] == (opacity == 1)


@pytest.mark.parametrize("rgba", ["", "NaN 0 1 1", "0 0 0", "0 1e999 1 1"])
def test_negative_preserve_embedded_material(rgba):
    assert material(rgba) == {"embedded": True}
