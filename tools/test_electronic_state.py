"""Check completeness, phase independence and SCF stopping semantics."""
import unittest

from oracle import float_bits
import validate_electrons as fixed
import validate_scf as scf


class ElectronicEvidence(unittest.TestCase):
    def test_convergence_cannot_be_claimed_after_a_skipped_step(self):
        history = [0] * 801
        history[0] = float_bits(2.)
        history[8] = float_bits(scf.TR2)
        history[16] = float_bits(scf.TR2/2)
        self.assertTrue(scf.converged(history))
        history[15] = float_bits(-3.5)
        final = scf.final_state(history)
        self.assertEqual(final["steps"], 2)
        self.assertEqual(int(final["total_energy"], 16), history[15])
        self.assertEqual(int(final["dr2"], 16), history[16])
        for index, value in ((0,2.5),(0,0.),(0,101.),(8,0.),(16,-1.),(16,scf.TR2),
                             (16,float("nan")),(24,1.)):
            row = history.copy()
            row[index] = float_bits(value)
            self.assertFalse(scf.converged(row))

    def test_occupied_projector_and_density_are_independent_requirements(self):
        record = [0] * fixed.WIDTH
        offset = 0
        for key, size in fixed.STAGES.items():
            if key == "charge":
                record[offset] = float_bits(8.)
            if key == "rho_r":
                density = offset
            offset += size
        phased = record.copy()
        for band in range(fixed.M):
            index = offset+2*(fixed.N+1)*band
            record[index] = float_bits(1.)
            phased[index+1] = float_bits(-1.)
        check = lambda row: fixed.compare([None],[record],[row])["failed_cases"]
        self.assertEqual(check(phased), 0)
        for index in (density, offset+1, fixed.WIDTH-1):
            corrupted = phased.copy()
            corrupted[index] = float_bits(0.5)
            self.assertEqual(check(corrupted), 1)
        with self.assertRaises(ValueError):
            check(phased[:-1])
