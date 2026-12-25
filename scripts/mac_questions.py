"""Counterfactual, one-ID answers for the Mac character-access experiment.

Locations and codes are disjoint across task splits, not necessarily across
pretraining. All labels are present in the document. Addresses are evaluation
metadata, never part of the text. Group rows before resampling or splitting.
"""

import random
from functools import cache

from scripts.mac_codec import TOKENIZER

_SPLITS = ("train", "dev", "test")
_PLACES = {
    "zh": (
        (
            "南京 广州 上海 江西 青海 云南 河北 湖南 济南 青岛 台湾 台中 重庆 天津 成都 杭州 徐州 "
            "贵州 福州 泉州 兰州 合肥 昆明 武汉 吉林 沈阳 洛阳 长沙 长春 南昌 太原 宁波 大连 广东 "
            "四川 安徽 辽宁 新疆 西藏 福建 浙江 江苏 甘肃 中国 日本 韩国 美国 英国 法国 德国 俄国 "
            "印度 瑞士 东北 西北 华北 北美 南美 西亚 欧洲 亚洲 澳洲 非洲 海口 松山 唐山 泰山 江南 长安 金华"
        ),
        "东京 山西 台北 海南 金山 泰国 苏州",
        "北京 广西 湖北 东南 西安 山东 中美",
    ),
    "en": (
        (
            "Boston Miami Houston Chicago Texas Austin Dallas Queens Oslo Madrid Cairo Seoul "
            "Venice Moscow Vienna Dublin Tokyo Java Sydney Taipei Korea Spain Norway Russia "
            "India France Peru Sudan Ghana Brazil Sweden Canada Europe Egypt Kenya Manila Asia "
            "Africa America Turkey Nice Kansas Ohio Utah Mexico Maine Memphis Diego Ottawa "
            "Tampa Denmark Oxford Porto Lagos Poland York Iraq"
        ),
        "Paris London Denver Munich Milan China Iran",
        "Japan Rome Berlin Cuba Lima Chile Italy",
    ),
}
_HEADERS = {
    "zh": ("货物", "运输记录", "包裹"),
    "en": ("Shipment", "Parcel", "Freight record"),
}
_LABELS = {"zh": ("起点", "终点", "编号"), "en": ("From", "To", "Code")}
_TASKS = (
    ("source", 0, -1, "起点是哪里？", "Where is it from?"),
    ("destination", 1, -1, "终点是哪里？", "Where is it going?"),
    ("source_char", 0, 1, "起点的第二个字是什么？", "Second letter of the origin?"),
    ("code_char", 2, 1, "编号的第二位数字是什么？", "Second digit of the code?"),
)


@cache
def _encode(text):
    return tuple(TOKENIZER.encode(text))


def _single(text):
    (token,) = _encode(text)
    return token


def _codes(part):
    # Every split sees all ten middle digits and all ten outer contexts.
    # Rotate the assignment so the same ID never occurs in two splits.
    portions = (slice(0, 6), slice(6, 8), slice(8, 10))
    digits = "6175029483" * 2
    return [
        [outer[0] + c + outer[1] for c in digits[j : j + 10][portions[part]]]
        for j, outer in enumerate(
            ["10", "12", "13", "14", "15", "16", "17", "18", "19", "20"]
        )
    ]


def make(split: str, n: int, seed: int = 0) -> list[dict]:
    """Produce n records, each with four queries times three edited versions."""
    if split not in _SPLITS or n < 0:
        raise ValueError("Expected train/dev/test and nonnegative document count")
    part = _SPLITS.index(split)
    rng = random.Random(f"mac-qa/{split}/{seed}")
    codes = _codes(part)
    rows = []
    for i in range(n):
        lang = ("zh", "en")[i % 2]
        places = _PLACES[lang][part].split()
        src = rng.choice(places)
        dst = rng.choice([p for p in places if p[1] != src[1]])
        code, change = rng.sample(rng.choice(codes), 2)
        doc = list(_encode(rng.choice(_HEADERS[lang])))
        positions = {}
        for field in rng.sample(range(3), 3):
            doc.extend(_encode(f"|{_LABELS[lang][field]}="))
            positions[field] = len(doc)
            doc.append(_single((src, dst, code)[field]))
        variants = {"base": doc, "swap": doc.copy(), "edit": doc.copy()}
        variants["swap"][positions[0]] = _single(dst)
        variants["swap"][positions[1]] = _single(src)
        variants["edit"][positions[2]] = _single(change)
        for j, (task, field, index, zh, en) in enumerate(_TASKS):
            query = list(_encode(zh if lang == "zh" else en))
            addr = positions[field]
            for variant, text_ids in variants.items():
                target = text_ids[addr]
                if index >= 0:
                    target = _single(TOKENIZER.decode([target])[index])
                rows.append(
                    {
                        "doc": text_ids,
                        "query": query,
                        "answer": target,
                        "address": addr,
                        "candidates": sorted(positions.values()),
                        "lang": lang,
                        "task": task,
                        "group": i * len(_TASKS) + j,
                        "variant": variant,
                        "index": index,
                        "doc_id": i,
                    }
                )
    return rows
