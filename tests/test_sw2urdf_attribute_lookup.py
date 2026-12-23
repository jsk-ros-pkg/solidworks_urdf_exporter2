"""Which SW2URDF attribute the configuration is read from.

The add-in looks only at ``Attribute`` features and matches the attribute's
own name, in the order ``URDF Export Configuration (v1.4)``, ``(v1.3)``, then
the unversioned name (``ConfigurationSerialization.cs``).  An assembly saved
by the add-in can keep the legacy entry before the ``(v1.4)`` one, and the
add-in groups its entries in a feature-tree folder named
``URDF Export Configuration``.
"""
import pytest

from sw2robot.exporter.model import (
    extract_reference_geometry,
    extract_sw2urdf_attribute,
)
from sw2robot.exporter.modelparts import com_document, com_parts

LEGACY = '<?xml version="1.0" encoding="utf-16"?><SerialNode/>'
V13 = '<Link xmlns="http://schemas.datacontract.org/2004/07/SW2URDF">v13</Link>'
V14 = '<Link xmlns="http://schemas.datacontract.org/2004/07/SW2URDF">v14</Link>'


class _Parameter:
    def __init__(self, value):
        self._value = value

    def GetStringValue(self):
        return self._value


class _Attribute:
    def __init__(self, name, payload):
        self._name = name
        self._payload = payload

    def GetName(self):
        return self._name

    def GetParameter(self, name):
        return _Parameter(self._payload) if name == "data" else None


class _Feature:
    def __init__(self, name, kind, specific=None):
        self.Name = name
        self._kind = kind
        self._specific = specific

    def GetTypeName2(self):
        return self._kind

    def GetSpecificFeature2(self):
        return self._specific


def _folder(name="URDF Export Configuration"):
    return _Feature(name, "FtrFolder")


def _attribute(name, payload, feature_name=None):
    return _Feature(feature_name or name, "Attribute",
                    _Attribute(name, payload))


class _FeatureManager:
    def __init__(self, features):
        self._features = features

    def GetFeatures(self, _top_level_only):
        return self._features


class _Document:
    Extension = None

    def __init__(self, features):
        self.FeatureManager = _FeatureManager(features)


@pytest.fixture(autouse=True)
def _no_com(monkeypatch):
    for module in (com_parts, com_document):
        monkeypatch.setattr(module, "as_iface", lambda obj, _name: obj)


def _both_readers(features):
    doc = _Document(features)
    _frames, _axes, marker, payload = extract_reference_geometry(doc)
    assert extract_sw2urdf_attribute(doc) == (marker, payload)
    return marker, payload


def test_v14_wins_over_earlier_legacy_entry():
    assert _both_readers([
        _attribute("URDF Export Configuration", LEGACY),
        _Feature("URDF Reference", "3DProfileFeature"),
        _attribute("URDF Export Configuration (v1.4)", V14),
    ]) == ("URDF Export Configuration (v1.4)", V14)


def test_folder_is_skipped_and_add_in_order_is_followed():
    assert _both_readers([
        _folder(),
        _attribute("URDF Export Configuration", LEGACY),
        _attribute("URDF Export Configuration (v1.3)", V13),
        _attribute("URDF Export Configuration (v1.4)", V14),
    ]) == ("URDF Export Configuration (v1.4)", V14)


def test_v13_wins_over_legacy_entry():
    assert _both_readers([
        _folder(),
        _attribute("URDF Export Configuration", LEGACY),
        _attribute("URDF Export Configuration (v1.3)", V13),
    ]) == ("URDF Export Configuration (v1.3)", V13)


def test_attribute_is_matched_by_its_own_name():
    # the folder carries the attribute name; the attribute feature does not
    assert _both_readers([
        _folder(),
        _attribute("URDF Export Configuration (v1.4)", V14,
                   feature_name="Default"),
    ]) == ("URDF Export Configuration (v1.4)", V14)


def test_legacy_entry_alone_is_still_read():
    assert _both_readers([
        _attribute("URDF Export Configuration", LEGACY),
    ]) == ("URDF Export Configuration", LEGACY)


def test_no_sw2urdf_attribute():
    assert _both_readers([
        _Feature("Origin_global", "CoordSys"),
        _attribute("Some Other Attribute", "x"),
    ]) == (None, None)
