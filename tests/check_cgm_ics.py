"""Optional dimensional cross-check. Add CGM_ICs/pysrc to PYTHONPATH."""

import numpy as np
import solve_ode as cgm
import unit_system as us

from movingmesh.cgm import GAMMA, OUTER, TCUT, TVIR, Flow

# Choose R_circ = 1 kpc, n_H = 1 cm^-3 at rho = 1, and v_c = 200 km/s.
# These are conversion factors for this check, not a physical galaxy model.
VC = 200.
V = VC*us.KM_TO_CM
D = us.M_P_G/cgm.GC.X
TEMP = V**2*cgm.GC.MU*us.M_P_G/us.K_B_ERG_PER_K
MDOT = D*us.KPC_TO_CM**2*V/us.MSUN_PER_YR_TO_G_PER_S


class PowerLaw(cgm.Cooling):
    def lambda_cgs(self, T, n):
        return D*V**3/us.KPC_TO_CM*(T/(TEMP*TVIR))**(-.5)

    def dln_lambda_dln_T(self, T, n):
        return -.5

    def dln_lambda_dln_rho(self, T, n):
        return 0.


class Sphere(cgm.Potential):
    def vc_kms(self, r):
        return VC

    def phi_kms2(self, r):
        return VC**2*(np.log(r/OUTER)-1.)

    def dln_vc_dln_r(self, r):
        return 0.


def check(sonic):
    flow = Flow(sonic)
    # Compare through the critical point, ending just above the cutoff.
    sol = cgm.shoot_from_R_sonic_outer_temperature(
        Sphere(), PowerLaw(), sonic, OUTER, TEMP/GAMMA, OUTER, .4*sonic,
        method="DOP853", min_temperature_K=TEMP*TCUT, atol=1.e-10, rtol=1.e-10)
    r = np.minimum(sol.radius_kpc, OUTER)
    np.testing.assert_allclose([r.min(), r.max()], [.4*sonic, OUTER])
    rho, u, T = flow.spherical(r)
    ratios = [sol.mass_flow_rate_Msun_per_yr/(flow.mdot*MDOT), sol.density_cgs/(rho*D),
              sol.velocity_kms/(u*VC), sol.temperature_K/(T*TEMP)]
    errors = np.array([np.max(abs(ratio-1)) for ratio in ratios])
    print(f"Rs={sonic:g}, {len(r)} samples, max relative errors (Mdot, rho, u, T) = {errors}")
    assert np.all(errors < 1.e-6)


if __name__ == "__main__":
    for s in (.1, 10.):
        check(s)
