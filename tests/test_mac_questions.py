import unittest
from collections import defaultdict
from itertools import combinations

from senlin_tokenizer_rs import Tokenizer

from scripts.mac_questions import _PLACES, _codes, make


class MacQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = Tokenizer()

    def test_split_disjoint_wholes_covered_parts(self):
        pools = [[set(s.split()) for s in names] for names in _PLACES.values()]
        pools.append([{s for group in _codes(i) for s in group} for i in range(3)])
        for train, dev, test in pools:
            for a, b in combinations((train, dev, test), 2):
                self.assertTrue(a.isdisjoint(b))
            self.assertTrue(set("".join(dev | test)) <= set("".join(train)))
            self.assertTrue({s[1] for s in dev | test} <= {s[1] for s in train})
            for word in train | dev | test:
                self.assertEqual(len(self.codec.encode(word)), 1)
                self.assertEqual(len(self.codec.encode(word[1])), 1)

    def test_counterfactuals(self):
        t = self.codec
        for split in ("train", "dev", "test"):
            rows = make(split, 100, 73)
            self.assertEqual(len(rows), 1200)
            self.assertEqual(rows, make(split, 100, 73))
            indices = defaultdict(set)
            for base, swap, edit in zip(*[rows[j::3] for j in range(3)], strict=True):
                triple = (base, swap, edit)
                self.assertEqual(
                    [r["variant"] for r in triple], ["base", "swap", "edit"]
                )
                for field in ("query", "group", "task", "address", "candidates"):
                    self.assertTrue(all(r[field] == base[field] for r in triple))
                same, changed = (
                    (swap, edit) if base["task"] == "code_char" else (edit, swap)
                )
                self.assertEqual(base["answer"], same["answer"])
                self.assertNotEqual(base["answer"], changed["answer"])
                for row in triple:
                    doc = row["doc"]
                    self.assertLessEqual(len(doc) + len(row["query"]) + 3, 64)
                    self.assertEqual(t.encode(t.decode(doc)), doc)
                    address = row["address"]
                    positions = row["candidates"]
                    self.assertEqual(
                        positions, list(range(positions[0], positions[0] + 12, 4))
                    )
                    indices[row["lang"], row["task"]].add(positions.index(address))
                    value = t.decode([doc[address]])
                    answer = value if row["index"] == -1 else value[1]
                    self.assertEqual(t.decode([row["answer"]]), answer)
                    label = t.decode(doc[:address]).rsplit("|", 1)[1]
                    valid = {
                        "source": ("起点=", "From="),
                        "destination": ("终点=", "To="),
                        "source_char": ("起点=", "From="),
                        "code_char": ("编号=", "Code="),
                    }
                    self.assertIn(label, valid[row["task"]])
            self.assertEqual(len(indices), 8)
            self.assertTrue(
                all(locations == {0, 1, 2} for locations in indices.values())
            )


class PositionTests(unittest.TestCase):
    def test_two_positions_same_evidence(self):
        from scripts.mac_read import alternate

        t = Tokenizer()
        for split in ("train", "dev", "test"):
            samples = alternate(make(split, 20, 821))
            self.assertEqual(len(samples), 360)
            for i in range(0, len(samples), 18):
                for j in (i + 6, i + 12):
                    for a, b in zip(
                        samples[j : j + 3], samples[j + 3 : j + 6], strict=True
                    ):
                        self.assertEqual(a["doc"], b["doc"])
                        self.assertEqual(a["variant"], b["variant"])
                        self.assertEqual(a["address"], b["address"])
                        self.assertNotEqual(a["query"], b["query"])
                        self.assertNotEqual(a["index"], b["index"])
                        for row in (a, b):
                            word = t.decode([row["doc"][row["address"]]])
                            self.assertEqual(
                                t.decode([row["answer"]]), word[row["index"]]
                            )
