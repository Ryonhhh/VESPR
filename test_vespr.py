from unittest import TestCase

import numpy as np

from vespr import Planner, train
from views import calibrate, compute, cosines, pack, partition, select


class Views(TestCase):
    def test_partition(self):
        units = [[1, 0]] * 3 + [[0, 1]] * 3
        self.assertEqual(partition("test", "a", units, [2] * 6), [(0, 3), (3, 6)])
        self.assertEqual(partition("test", "a", units[:3], [2] * 3), [(0, 3)])

    def test_selection(self):
        candidates = [(["a", "b"], np.eye(2), np.array([1, 0]))]
        args = cosines([1, 0], candidates)
        lengths = {"a": 8, "b": 8}
        ref, z, _ = compute(*args, lengths, {})
        threshold = calibrate([[(ref, z, ["a"])]])
        self.assertEqual(select(*args, lengths, {}, threshold), ["a"])
        deps = {"a": ["b"], "b": ["a"]}
        selected = select(*args, lengths, deps, threshold)
        self.assertEqual(pack(selected, [["a", "b"]]), ("a",))
        self.assertEqual(select(*args, lengths, {"a": ["c"]}, threshold), [])


class Replay(TestCase):
    def test_train(self):
        fine = {"a": [1] * 16, "b": [2] * 16}
        full = {"p": fine["a"] + fine["b"]}
        history = [(["a"], [], [q]) for q in range(4)]
        parents = [(["p"], [], [q]) for q in range(4)]
        name, model = train([], (fine, history), (full, parents), capacity=3)
        self.assertEqual(name, "views")
        with model:
            self.assertEqual(model.serve(["a"], [], [4]), (("a",), 17, 0))
            self.assertEqual(model.serve(["b", "a"], [], [5]), (("a", "b"), 33, 16))

    def test_blocks(self):
        atoms = {"x": [2] * 15, "y": [3] * 15}
        for policy in ("lru", "lru2", "support"):
            with Planner([1], atoms, [["x"], ["y"]], 1, [0, 0.5, 1], policy) as model:
                hits = [model.serve([v], [], [7])[2] for v in "xxyx"]
                self.assertEqual(hits, [0, 16, 0, 0])
                self.assertEqual(model.serve([], [], [0] * 15)[2], 0)
                self.assertEqual(model.serve([], [], [0] * 15)[2], 0)
