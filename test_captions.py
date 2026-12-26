import unittest
from io import StringIO
from captions import parse_rows, image_splits, train_counts


class CaptionTests(unittest.TestCase):
    def test_indexed_and_commas(self):
        rows = 'image,number,caption\na.jpg,0,"Two dogs, one blue ball"\na.jpg,1,2 dogs, running\n'
        self.assertEqual(parse_rows(StringIO(rows)), {"a.jpg": ["two dogs, one blue ball", "2 dogs, running"]})

    def test_pair_keeps_number(self):
        self.assertEqual(parse_rows(StringIO('image,caption\na.jpg,3 dogs play'))["a.jpg"], ["3 dogs play"])

    def test_mislabeled_header(self):
        rows = 'image,caption\na.jpg,0,a dog'
        with self.assertRaises(ValueError):
            parse_rows(StringIO(rows))
        self.assertEqual(parse_rows(StringIO(rows), "indexed")["a.jpg"], ["a dog"])

    def test_pipe_and_token(self):
        for data in ["image|id|caption\na.jpg|0|a dog", "a.jpg#0\ta dog"]:
            self.assertEqual(parse_rows(StringIO(data)), {"a.jpg": ["a dog"]})

    def test_bad_rows(self):
        for row in ("a.jpg,0,", "a.jpg,0,dog\na.jpg,0,dog", "a.jpg,x,dog", "../a.jpg,0,dog"):
            with self.assertRaises(ValueError):
                parse_rows(StringIO("image,id,caption\n" + row))

    def test_training_only(self):
        data = {str(i): [f"unique{i} dog"] for i in range(8)}
        parts = image_splits(data, (3, 2, 2))
        self.assertEqual(parts, image_splits(dict(reversed(list(data.items()))), (3, 2, 2)))
        all_ids = sum(parts.values(), [])
        self.assertEqual(sorted(all_ids), sorted(data))
        counts = train_counts(data, parts)
        self.assertEqual(counts["dog"], 3)
        for key in parts["val"] + parts["test"] + parts["unused"]:
            self.assertNotIn("unique" + key, counts)

    def test_original_counts(self):
        parts = image_splits({str(i): [] for i in range(31783)})
        self.assertEqual([len(p) for p in parts.values()], [29000,1014,1000,769])


if __name__ == "__main__":
    unittest.main()
