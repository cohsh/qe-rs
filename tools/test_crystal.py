"""Reject missing, repeated, malformed and numerically different PW observations."""

import io
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import oracle
import validate_crystal as pw


def framed(data):
    size = struct.pack("<I", len(data))
    return size + data + size


class CrystalChecks(unittest.TestCase):
    def test_density_records_must_have_matching_trailers_and_distinct_triplets(self):
        words = [oracle.float_bits(x) for x in (1.0, 0.0, 0.5, -0.0)]
        head = framed(struct.pack("<iii", 0, 2, 1)) + framed(bytes(72))
        indices = framed(struct.pack("<6i", 0, 0, 0, 1, -1, 0))
        data = framed(struct.pack("<4Q", *words))

        def decode(record):
            with patch.object(Path, "open", return_value=io.BytesIO(record)):
                return pw.binary_density(Path("density"), 2)

        self.assertEqual(decode(head + indices + data)[1, -1, 0], (0.5, 0.0))
        for bad in (
            head + indices + data[:-1],
            head + framed(bytes(24)) + data,
            head + indices + data + b"x",
            head + indices + framed(bytes(16)),
        ):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_reference_units_and_weighted_occupations(self):
        xml = pw.ElementTree.fromstring("""<output><band_structure><nks>1</nks><nbnd>2</nbnd>
             <ks_energies><npw>10</npw><k_point weight="2">0.25 0 0</k_point>
             <eigenvalues>-1 2</eigenvalues><occupations>1 0</occupations></ks_energies>
             </band_structure></output>""")
        self.assertEqual(pw.band_blocks(xml, True)[0][3:], ([-2.0, 4.0], [2.0, 0.0]))
        xml.find("band_structure/nbnd").text = "3"
        with self.assertRaises(ValueError):
            pw.band_blocks(xml, False)

    def test_observables_are_compared_by_index_and_miller_vector(self):
        expected = dict(
            bands=[(20, (0.0, 0.0, 0.0), 2.0, [-1.0], [2.0])],
            rho={(0, 0, 0): (0.25, 0.0), (1, 0, 0): (0.125, 0.0)},
            grid=((8, 8, 8),) * 2,
            electrons=16.0,
            volume=64.0,
            steps=2,
            dr2=0.0,
            path=[],
            history=[(0.0, 1.0), (0.0, 0.0)],
            forces={k: [0.0] * 3 for k in ("force", *pw.FORCES)},
            energy={k: 0.0 for k in pw.ENERGIES},
        )

        def failures(**updates):
            return pw.compare(["ar"], [expected], [expected | updates])["failed_cases"]

        self.assertEqual(failures(rho=dict(reversed(list(expected["rho"].items())))), 0)
        self.assertEqual(failures(electrons=15.0), 1)
        self.assertEqual(failures(history=[(0.0, 0.5), (0.0, 0.0)]), 1)
        self.assertEqual(failures(energy=expected["energy"] | {"etot": float("nan")}), 1)
        self.assertEqual(failures(forces=expected["forces"] | {"force": [0.0, 0.0, 1.0]}), 1)
        for bad in (dict(steps=0), dict(dr2=pw.CONV_THR), dict(bands=[]), dict(rho={}), dict(grid=((8, 8, 9),) * 2)):
            with self.assertRaises(ValueError):
                failures(**bad)
