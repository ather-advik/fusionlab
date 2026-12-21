from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fusionlab import energy_balance,exact_uniform,integrate,magnetic,speed_from_pitch


class FusionTests(unittest.TestCase):
    def test_field_has_zero_divergence(self):
        p=np.array([.8,.3,2.])
        eps=1e-5
        divergence=sum((magnetic(p+delta,.04)[i]-magnetic(p-delta,.04)[i])/(2*eps)
                       for i,delta in enumerate(eps*np.eye(3)))
        self.assertAlmostEqual(divergence,0,places=9)

    def test_boris_conserves_energy_and_tracks_uniform_helix(self):
        t,states,_=integrate(np.r_[np.zeros(3),speed_from_pitch(40)],.01,8)
        np.testing.assert_allclose(np.linalg.norm(states[:,3:],axis=1),1,atol=1e-13)
        np.testing.assert_allclose(states[:,:3],exact_uniform(t,40),atol=2e-4)

    def test_energy_balance_fixed_point(self):
        np.testing.assert_allclose(energy_balance([0,1,15],3,1.5,2),3)
