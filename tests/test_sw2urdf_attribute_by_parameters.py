"""SW2URDF attribute whose own name does not carry the configuration name.

An assembly saved by the add-in can hold the configuration in an
``Attribute`` feature named ``Default`` whose ``IAttribute.GetName()`` also
reads back ``Default``.  Only the feature-tree folder is named ``URDF Export
Configuration``.  The attribute still carries the add-in's parameters:
``data`` (the link XML), ``name``, ``date`` and ``exporterVersion``.
"""
import pytest

from sw2robot.exporter.model import (
    extract_reference_geometry,
    extract_sw2urdf_attribute,
)
from sw2robot.exporter.modelparts import com_document, com_parts

V13 = '<Link xmlns="http://schemas.datacontract.org/2004/07/SW2URDF">v13</Link>'
V14 = '<Link xmlns="http://schemas.datacontract.org/2004/07/SW2URDF">v14</Link>'


class _Parameter:
    def __init__(self, value):
        self._value = value

    def GetStringValue(self):
        return self._value


class _Attribute:
    def __init__(self, name, parameters):
        self._name = name
        self._parameters = parameters

    def GetName(self):
        return self._name

    def GetParameter(self, name):
        if name in self._parameters:
            return _Parameter(self._parameters[name])
        return None


class _Feature:
    def __init__(self, name, kind, specific=None):
        self.Name = name
        self._kind = kind
        self._specific = specific

    def GetTypeName2(self):
        return self._kind

    def GetSpecificFeature2(self):
        return self._specific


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


def _folder():
    return _Feature("URDF Export Configuration", "FtrFolder")


def _add_in_attribute(payload, version="1.4", name="Default"):
    """An attribute shaped like the add-in's, under a generic name."""
    return _Feature(name, "Attribute", _Attribute(name, {
        "data": payload,
        "name": "config1",
        "date": "2026-12-01T10:00:00",
        "exporterVersion": version,
    }))


def _other_attribute(name="Default"):
    """Some other add-in's attribute that also has a ``data`` parameter."""
    return _Feature(name, "Attribute", _Attribute(name, {"data": "x"}))


def _both_readers(features):
    doc = _Document(features)
    _frames, _axes, marker, payload = extract_reference_geometry(doc)
    assert extract_sw2urdf_attribute(doc) == (marker, payload)
    return marker, payload


def test_attribute_named_default_is_found_by_its_parameters():
    assert _both_readers([
        _folder(),
        _add_in_attribute(V14),
    ]) == ("URDF Export Configuration (v1.4)", V14)


def test_folder_alone_is_not_a_configuration():
    assert _both_readers([_folder()]) == (None, None)


def test_attribute_without_exporter_version_is_not_taken():
    assert _both_readers([
        _folder(),
        _other_attribute(),
    ]) == (None, None)


def test_newest_exporter_version_wins():
    assert _both_readers([
        _folder(),
        _add_in_attribute(V13, version="1.3", name="Default"),
        _add_in_attribute(V14, version="1.4", name="Default2"),
    ]) == ("URDF Export Configuration (v1.4)", V14)


def test_attribute_matched_by_name_wins_over_parameters():
    named = _Feature(
        "URDF Export Configuration (v1.3)", "Attribute",
        _Attribute("URDF Export Configuration (v1.3)", {"data": V13}))
    assert _both_readers([
        _folder(),
        _add_in_attribute(V14),
        named,
    ]) == ("URDF Export Configuration (v1.3)", V13)
