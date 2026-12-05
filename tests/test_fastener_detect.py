"""Standard-hardware detection (is_fastener_part) + edge welding.

A bolt threaded into a tapped hole is a concentric mate the joint classifier
reads as a hinge, so every screw/nut/washer/pin spawns a spurious revolute.
is_fastener_part flags them off their library folder + catalogue naming so the
build welds them rigid -- without touching real mechanism parts (bearings, the
harmonic drive, the motor shaft) or the in-house links (sheet metal, the
3D-printed AprilTag marker)."""
import pytest

from sw2robot.exporter.model import classify_edge_auto, is_fastener_part


def p(folder, name, ext="SLDPRT"):
    return rf"X\Parts\{folder}\{name}.{ext}"


# (folder, part-name, expected) drawn from a real ReSEnCHiMan joint module
CASES = [
    # --- fasteners: weld fixed ---
    ("Bolt", "hex-socket-head-cap_M3x6", True),
    ("Bolt", "hex_socket_head_cap_M4x10", True),
    ("clinching-nut", "FS-M3-1-3W", True),
    ("Pin", "Pint_fai6_L12", True),       # folder "Pin" is the tell
    ("Washer", "plain-washer-M3", True),
    ("Screw", "M2.5x8", True),            # size designation only
    # --- NOT fasteners: keep as real links ---
    ("3DPrinter", "DummyAprilTag", False),          # the AR marker -- must stay
    ("MetalSheet", "MotorFrame_2_Cover", False),
    ("HarmonicDrive", "CSD-20-160-Circular", False),  # the real joint
    ("Gear", "Pinion_gear", False),       # 'pin' must not match 'pinion'
    ("Motor", "Spindle_AT4130", False),   # 'pin' must not match 'spindle'
    ("Bearing", "NSK_MR126ZZ", False),
    # NejiNeji connector parts merely CONTAIN 'screw' -- not fasteners
    ("Connector", "screwlock_male_hard_jointbase_v4", False),
    ("Connector", "ScrewRing_F", False),
    # the driven screw of a linear axis turns in its bearings -- a real motion
    ("LinearModule", "Screw_Rod", False),
    ("Axis", "LeadScrew_T8x8", False),
    ("Axis", "ball_screw_SFU1204", False),
    ("Axis", "ball_screw_nut", False),
    ("Axis", "ボールねじ_12", False),
    ("Axis", "lead_screw_M8x300", False),
    ("BallScrew", "M3x6", True),          # the bolts kept beside it still weld
    # 'washer' inside "dishwasher" is the appliance, whose door and racks move
    ("Kitchen", "dishwasher_door", False),
    ("Dishwasher", "rack_upper", False),
    ("Hardware", "lockwasher_M4", True),  # a compound washer is still hardware
    ("Hardware", "spring_washer", True),
    # servo-kit catalogue codes: pan/countersunk head, tapping or machine
    ("LiDAR_LD19_3D", "PA2X6_1", True),
    ("Servo", "PM2x4", True),
    ("Servo", "KB3*8", True),
    ("Parts", "SPA2X6_holder", False),    # a code inside a longer word
    # a pin COUNT or an electrical pin is not a dowel pin
    ("parts", "Raspberry Pi Zero 2 W with 40 pin male connector v4", False),
    ("Electronics", "2-pin_JST", False),
    ("Electronics", "pin_header_2x20", False),
    ("Electronics", "40ピンヘッダ", False),
    ("Hardware", "dowel_pin_3x10", True),
    ("Hardware", "スプリングピン", True),
    # MISUMI catalogue numbers: cap screws (CB, stainless SCB) and nuts
    ("dynarm", "CB4-10", True),
    ("dynarm", "CB4-10-1", True),         # the component instance
    ("dynarm", "SCB2_5_6", True),         # SCB2.5-6 as a file name
    ("dynarm", "SLBNR3", True),
    ("dynarm", "LBNR4-2", True),
    ("tnasu", "CBSS2_4", True),           # extra-low-head cap screw
    ("tnasu", "CBSTS4-5-1", True),        # its stainless version
    ("Circuit", "CB1-2_board", False),    # only the whole name is a code
    ("Parts", "CB3_8_pla", True),         # a 3D-printed copy
    ("Parts", "SLBNR3_pla-12", True),
    ("Parts", "CB3_10_PETG", True),
    ("Parts", "CB3_8_plate", False),      # a word, not a print material
    ("Parts", "MSSF2_3-1", True),          # set screw
    ("Parts", "MSSF2.6-3", True),
    ("Parts", "MSSFS3-8", True),           # its stainless version
    ("Parts", "MSSF_bracket", False),
    ("Parts", "SLBNR2_5-3", True),         # SLBNR2.5 as a file name
    ("Parts", "CBR-10", False),
    # MISUMI shim rings and frame brackets: free in their mates, fixed in use
    ("saqiel", "CIMRS4-9-0.2", True),
    ("saqiel", "CIMRS4-9-0.2-3", True),
    ("saqiel", "ﾐﾗｰCIMRS4-9-0.2", True),   # a mirrored copy
    ("ramiel2", "CIMRS8_10_0_3", True),
    ("tricycle", "HBLFSN6_SEP_3", True),
    ("tricycle", "HBLFSSW6-SET.stp", True),
    ("tricycle", "HBLFSSW6_.stp", True),
    ("saqiel", "HBLFSDK6_b", False),       # another bracket family, unverified
    ("Parts", "CIMRSX", False),
    ("Parts", "my_CIMRS4_holder", False),
]


@pytest.mark.parametrize("folder,name,want", CASES)
def test_is_fastener_part(folder, name, want):
    assert is_fastener_part(name, p(folder, name)) is want


def test_config_overrides_keep_and_extra():
    # not_fastener vetoes a would-be match; fastener: adds a custom one
    assert is_fastener_part("hex-socket-head-cap_M3x6",
                            p("Bolt", "hex-socket-head-cap_M3x6"),
                            keep=["hex-socket-head-cap"]) is False
    assert is_fastener_part("widget_42", p("Custom", "widget_42"),
                            extra=["widget"]) is True


def test_no_part_path_uses_name_only():
    assert is_fastener_part("M3x6_bolt", None) is True
    assert is_fastener_part("some_link", None) is False


def test_folder_read_is_os_independent():
    # part_path is captured on Windows (backslashes) but the build runs on
    # Linux too -- the library folder must parse regardless of host separator
    for sep in ("\\", "/"):
        path = sep.join(["X", "Parts", "Purchase", "clinching-nut",
                         "FS-M3-1-3W.SLDPRT"])
        assert is_fastener_part("FS-M3-1-3W", path) is True
    # a bare folder category ("Pin") on either separator
    assert is_fastener_part("Pint_fai6_L12", "X/Parts/Pin/Pint_fai6_L12.SLDPRT") \
        is True


def test_thread_callout_as_catalogue_field():
    # purchased hardware often carries the thread as a plain delimited field
    # rather than the "M4x8" size form -- each such screw would otherwise
    # spawn a spurious revolute per screw
    assert is_fastener_part("SSFJW8-31-M4-N4", None) is True
    assert is_fastener_part("BRACKET_M3_SPACER", None) is True
    assert is_fastener_part("part-M2.5", None) is True


def test_thread_callout_after_the_instance_path():
    # a part of an expanded sub-assembly is named "<instance>/<part>": the
    # thread field starting its own name counts as it does on its own
    assert is_fastener_part("unit-1/M3-10-female-male-2", None) is True
    assert is_fastener_part("unit-1/sub-2/M3_10_spacer-1", None) is True
    assert is_fastener_part("unit-1/MAGNET-1", None) is False
    # a motor's model code is no thread call-out
    assert is_fastener_part("frame-1/steer-1/m2006-1", None) is False
    assert is_fastener_part("M2006", None) is False


def test_thread_callout_does_not_overreach():
    # codes that merely START with M are structural, not threads
    for n in ("MB080xxxxxxDNx00", "MRA080BC055DSE00",
              "MAGNET_9.STEP", "MODULE_CAMERA_DS5_AWG_RGB_6.STEP"):
        assert is_fastener_part(n, None) is False, n


def test_fastener_rec_welds_fixed():
    # a flagged edge classifies fixed regardless of its (hinge-looking) mates
    rec = {"types": ["CONCENTRIC"], "axis": None, "mates": [], "fastener": True}
    jt, ax, note = classify_edge_auto(rec)
    assert jt == "fixed" and ax is None and "fastener" in note


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
