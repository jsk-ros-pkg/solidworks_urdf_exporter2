"""The fastener word lists read from data match the regexes they replaced."""

import importlib.resources
import json
import re

import pytest

from sw2robot.exporter import model

# The hand-written patterns the data file replaced, kept verbatim as the oracle.
_OLD_FASTENER_WORD = re.compile(
    r"(?i)(?:bolt|screw(?![a-z])|hex[\s_-]*socket|socket[\s_-]*head|"
    r"(?<!dish)washer|"
    r"[\s_-]nut\b|clinch|self[\s_-]*clinch|rivet|dowel|"
    r"(?<![a-z0-9])(?<![0-9][\s_-])pin(?![a-z])"
    r"(?![\s_-]*(?:header|connector|socket))|"
    r"[\s_-]stud\b|fastener|(?<![a-z])vida(?![a-z])|"
    r"螺[絲丝栓帽母釘钉]|[墊垫][片圈]|鉚釘|铆钉|"
    r"ねじ|ネジ|ビス|ボルト|ナット|ワッシャ|座金|止めねじ|皿ねじ|"
    r"(?<!\d)ピン(?!ヘッダ|ソケット|コネクタ))")
_OLD_MOTION_SCREW = re.compile(
    r"(?i)(?:lead|ball|feed|trapezoidal|acme)[\s_-]*screw|"
    r"screw[\s_-]*(?:rod|shaft|spindle)|"
    r"送りねじ|送りネジ|ボールねじ|ボールネジ|台形ねじ|リードスクリュー|"
    r"(?:[滾滚]珠|梯形)螺[絲丝]|[絲丝][杠杆桿槓]|螺[桿杆]")

# words of every language, with near misses around each boundary rule
_WORDS = [
    # English
    "bolt", "Bolt", "BOLT", "screw", "Screw", "screwlock", "ScrewRing",
    "screw2", "hex socket", "hex_socket", "HexSocket", "socket-head",
    "washer", "lockwasher", "dishwasher", "DishWasher", "dish washer",
    "nut", " nut", "_nut", "-nut", "walnut", "nutplate", "nut2",
    "clinch", "self-clinch", "rivet", "dowel", "pin", "Pin", "pinion",
    "40 pin", "2-pin", "2_pin", "a pin", "spin", "pin2", "pin header",
    "pin_connector", "pin-socket", "pinsocket", "pin head",
    "stud", "_stud", "-stud", "studio", " stud2", "fastener", "Fasteners",
    # Turkish
    "vida", "VIDA", "vidas", "avida", "1vida",
    # Chinese, Traditional and Simplified
    "六角螺絲", "六角螺丝", "螺栓", "螺帽", "螺母", "沉頭螺釘", "沉头螺钉",
    "平墊片", "平垫片", "彈簧墊圈", "弹簧垫圈", "抽芯鉚釘", "抽芯铆钉",
    "螺", "墊", "機架側板", "电机支架",
    # Japanese
    "ねじ", "ネジ", "ビス", "ボルト", "ナット", "ワッシャ", "座金",
    "止めねじ", "皿ねじ", "ピン", "平行ピン", "2ピン", "ピンヘッダ",
    "ピンソケット", "ピンコネクタ", "ピンゲージ",
    # motion screws
    "lead screw", "LeadScrew", "ball_screw", "feed-screw",
    "trapezoidal screw", "acme screw", "screw rod", "screw_shaft",
    "ScrewSpindle", "送りねじ", "送りネジ", "ボールねじ", "ボールネジ",
    "台形ねじ", "リードスクリュー", "滾珠螺絲", "滚珠螺丝", "梯形螺絲",
    "梯形螺丝", "丝杠", "丝杆", "絲桿", "絲槓", "丝桿", "螺桿", "螺杆",
    "螺丝杆", "滚珠丝杠螺母",
    # nothing
    "plate", "bracket", "",
]
_AROUND = ["{}", "x{}", "{}x", "1{}", "{}1", "M3 {}", "{} M3", "part_{}_v2",
           "lib/{}", "{}/part", "{}-1"]
_NAMES = sorted({a.format(w) for w in _WORDS for a in _AROUND})


@pytest.mark.parametrize(("new", "old"), [
    (model._FASTENER_WORD, _OLD_FASTENER_WORD),
    (model._MOTION_SCREW, _OLD_MOTION_SCREW),
], ids=["fastener", "motion_screw"])
def test_data_patterns_match_the_same_names(new, old):
    differ = [n for n in _NAMES if bool(new.search(n)) != bool(old.search(n))]
    assert differ == []
    # the table exercises both outcomes
    assert any(old.search(n) for n in _NAMES)
    assert not all(old.search(n) for n in _NAMES)


def test_every_language_is_in_the_data():
    path = importlib.resources.files("sw2robot.exporter") / "data" / "fastener_words.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["fastener"]) == {"en", "tr", "zh", "ja"}
    assert set(data["motion_screw"]) == {"en", "ja", "zh"}


def test_an_entry_with_an_unknown_key_is_refused():
    with pytest.raises(ValueError, match="unknown keys"):
        model._word_pattern({"word": "bolt", "befor": "letter"})


def test_a_word_list_from_another_file(tmp_path):
    path = tmp_path / "words.json"
    path.write_text(json.dumps({"fastener": {"en": [
        {"word": "spring pin", "before": "alnum", "after": "letter"}]}}),
        encoding="utf-8")
    pattern = model._load_word_patterns(str(path))["fastener"]
    assert pattern.search("Spring_Pin-1")
    assert not pattern.search("springpins")
    assert not pattern.search("xspring pin")
