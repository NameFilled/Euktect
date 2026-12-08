import argparse
import csv
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from predict import benchmark_windows, encode_native, historical_windows
from euktect.contig_policy import contig_windows
from refine import read_probabilities, refine


class WindowTests(unittest.TestCase):
    def test_native_routing_keeps_benchmark_and_contig_policies_distinct(self):
        self.assertEqual(contig_windows(500), (None, ()))
        self.assertEqual(contig_windows(501), (500, ((0, 500), (1, 501))))
        sequence = b"A" * 750 + b"C" * 750
        self.assertEqual(benchmark_windows(sequence, 1000), [sequence[:1000], sequence[-1000:]])
        self.assertEqual(benchmark_windows(sequence, 500), [sequence[:500], sequence[500:1000], sequence[-500:]])
        self.assertEqual(benchmark_windows(sequence[:500], 1500), [sequence[:500]])

    def test_historical_padding_and_native_ambiguity(self):
        self.assertEqual(historical_windows(b"ACGT", 6, 10), [b"ACGTNN"])
        self.assertEqual(historical_windows(b"AAACCCG", 3, 2), [b"AAA", b"CCC"])
        with self.assertRaises(ValueError):
            encode_native(b"ACGTN")


class RefineTests(unittest.TestCase):
    def args(self, workdir):
        fasta = workdir / "mag assembly.fasta"
        fasta.write_text(">positive long description\nAAAA\n>negative\nCCCC\n>unscored\nGGGG\n")
        scores = workdir / "predictions file.csv"
        scores.write_text("sequence_id,label_0_probability,predict_label\npositive,0.9,0\nnegative,0.2,1\n")
        db = workdir / "test database"
        db.mkdir()
        command = workdir / "fake eukcc"
        command.write_text(r'''#!/usr/bin/env python3
import pathlib,sys
if "--version" in sys.argv:
    print("EukCC version 2.1.2")
    raise SystemExit()
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir()
if "--fail" in pathlib.Path(__file__).name:
    raise SystemExit(2)
fasta = pathlib.Path(sys.argv[sys.argv.index("--threads") + 2])
n = fasta.read_text().count(">")
(out / "eukcc.csv").write_text("completeness\tcontamination\n95\t" + ("3" if n == 1 else "11") + "\n")
''')
        command.chmod(0o755)
        return argparse.Namespace(fasta=fasta, prob_file=scores, workdir=workdir / "result with spaces",
                                  eukcc_db=db, eukcc=str(command), threads=1, input_MAG_quality="LQ",
                                  precision=Decimal("1e-16"), archived_search=True)

    def test_prediction_csv_connects_to_eukcc_and_preserves_ids(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            args = self.args(Path(tmp))
            refine(args)
            path, = (args.workdir / "refined_result").glob("*/*.fa")
            self.assertEqual(path.read_text(), ">positive\nAAAA\n")
            report, = (args.workdir / "report").glob("*.csv")
            with report.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual((rows[0]["goal"], rows[0]["outcome"], rows[0]["completeness"]),
                             ("HQ", "scored", "0.95"))

    def test_external_error_cannot_become_no_solution(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            args = self.args(Path(tmp))
            command = Path(args.eukcc)
            args.eukcc = str(command.rename(command.with_name("fake eukcc --fail")))
            with self.assertRaisesRegex(RuntimeError, "EukCC exited 2"):
                refine(args)
            self.assertFalse((args.workdir / "refined_result").exists())

    def test_rejects_invalid_probabilities(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            scores = Path(tmp) / "scores.csv"
            scores.write_text("sequence_id,label_0_probability\na,NaN\n")
            with self.assertRaises(ValueError):
                read_probabilities(scores)


if __name__ == "__main__":
    unittest.main()
