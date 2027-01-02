"""Objects that SolidWorks returns are wrapped without questions back to it.

pywin32 is Windows-only, so its part is played by stand-ins with the names
``wrap_without_asking`` uses."""
import types

import pytest

from sw2robot.exporter.swcom import wrap_without_asking


class _Raw:
    """A raw IDispatch that counts the questions it is asked."""

    def __init__(self, returns=None):
        self.returns = returns
        self.asked = 0

    def QueryInterface(self, *_):
        self.asked += 1
        return self

    def GetTypeInfo(self):
        self.asked += 1

    def InvokeTypes(self, *_):
        return self.returns


@pytest.fixture
def sw():
    """A client like ``win32com.client`` and a generated module of it."""
    client = types.ModuleType("client")
    client._PyIDispatchType = _Raw

    class DispatchBaseClass:
        def __init__(self, oobj=None):
            raw = getattr(oobj, "_oleobj_", oobj)
            self.__dict__["_oleobj_"] = raw.QueryInterface(self.CLSID)

        def _get_good_object_(self, obj, name=None, clsid=None):
            raise AssertionError("the asking way was taken")

    class CDispatch:
        def __init__(self, raw, name):
            self._oleobj_, self._username_ = raw, name

    client.DispatchBaseClass = DispatchBaseClass
    client.CDispatch = CDispatch
    client.Dispatch = lambda obj, *args: ("asked", obj)
    client.dynamic = types.SimpleNamespace(
        DumbDispatch=lambda raw, name, create: create(raw, name))

    mod = types.ModuleType("generated")

    class IFeature(DispatchBaseClass):
        CLSID = "{feature}"

        def GetNextFeature(self):
            return mod.Dispatch(self._oleobj_.InvokeTypes(), "next", "{feature}")

        def GetDefinition(self):
            return mod.Dispatch(self._oleobj_.InvokeTypes(), "definition", None)

    mod.IFeature = IFeature
    mod.DispatchBaseClass = DispatchBaseClass
    client.gencache = types.SimpleNamespace(
        GetClassForCLSID={"{feature}": IFeature}.get)
    before = DispatchBaseClass.__init__
    wrap_without_asking(mod, client)
    assert DispatchBaseClass.__init__ is before      # other programs' objects
    return types.SimpleNamespace(client=client, mod=mod)


def test_typed_result_is_wrapped_without_a_question(sw):
    after = _Raw()
    feature = sw.mod.IFeature(_Raw(returns=after)).GetNextFeature()
    assert type(feature) is sw.mod.IFeature
    assert feature._oleobj_ is after
    assert after.asked == 0


def test_untyped_result_and_what_it_returns(sw):
    after = _Raw()
    definition = sw.mod.IFeature(_Raw(returns=after)).GetDefinition()
    assert isinstance(definition, sw.client.CDispatch)
    nested = definition._wrap_dispatch_(_Raw(), "feature", "{feature}")
    assert type(nested) is sw.mod.IFeature
    unknown = definition._wrap_dispatch_(_Raw(), "other", "{not in the library}")
    assert isinstance(unknown, sw.client.CDispatch)
    assert after.asked == nested._oleobj_.asked == unknown._oleobj_.asked == 0


def test_property_values_keep_their_shape(sw):
    feature = sw.mod.IFeature(_Raw())
    raw = _Raw()
    got = feature._get_good_object_((1, (raw, "a"), None), "x", "{feature}")
    assert got[0] == 1 and got[1][1] == "a" and got[2] is None
    assert type(got[1][0]) is sw.mod.IFeature
    assert raw.asked == 0


def test_an_already_wrapped_object_is_still_asked(sw):
    """Casting a wrapper to another interface is pywin32's own business."""
    raw = _Raw()
    sw.mod.IFeature(types.SimpleNamespace(_oleobj_=raw))
    assert raw.asked == 1
