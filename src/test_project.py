from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import unittest
from itertools import islice, product
import prepare_data as prep
from prepare_data import np, pd
import distribution_shift as shift
import classification as clf
import double_descent as dd


class Checks(unittest.TestCase):
    def test_math(self):
        np.testing.assert_allclose(prep.survive(np.array([0., .25, 1.]), 2), [1, .5625, 0])
        self.assertAlmostEqual(shift.protection(np.array([.1, .3]), np.array([1., 0.])), .5)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            path.write_text("n,s,t,b\n1,AAAAAA,1,SB\n2,AAAAAA,2,WB\n3,AAAAAC,1,WB\n4,AAAAAD,5,NB\n")
            self.assertEqual(prep.expression(path).to_dict(), {"AAAAAA": .75, "AAAAAC": .25})

    def test_pipeline(self):
        with TemporaryDirectory() as folder, patch.object(prep, "DATA", Path(folder)), \
                patch.object(prep, "SELF_COUNT", 120000):
            out = Path(folder)
            keys = ["".join(s) for s in islice(product(prep.AA, repeat=6), prep.SELF_COUNT)]
            table = pd.DataFrame(dict(n=1, sequence=keys, tpm=np.arange(len(keys)), binding="SB"))
            for name in prep.FILES[:2]:
                table.to_csv(out / name, index=False)
            with (out / prep.FILES[2]).open("w") as f:
                for i, key in enumerate(keys):
                    print(key, key, keys[(i*7+1) % len(keys)], file=f)
            for small in [True, False]:
                weights, frame = prep.prepare(out, small)
                self.assertEqual(len(frame), 1000 if small else 10000)
                self.assertTrue((frame.neighbors == 2).all())
                shift.experiment(weights, frame, out)
                x = clf.encode(frame.index)
                self.assertTrue((x.sum(axis=1) == 6).all())
                groups = clf.splits(frame, out)
                clf.experiment(frame, x, groups, out)
                dd.experiment(frame, x, groups, out, small)
                self.assertEqual(len(pd.read_csv(out / "double_descent.csv")), 5 if small else 39)
                confusion = pd.read_csv(out / "classification.csv")
                self.assertTrue((confusion[["tn","fp","fn","tp"]].sum(axis=1) == len(frame)*.15).all())
                self.assertEqual(len(confusion), 2)


if __name__ == "__main__":
    unittest.main()
