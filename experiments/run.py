"""Test energy drift, position error and single-particle mirror escapes."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fusionlab import exact_uniform, integrate, speed_from_pitch


def main():
    solvers=("Euler","RK4","Boris")
    uniform=[]
    for method in solvers:
        for dt in (.04,.08,.16,.32):
            t,path,_=integrate(np.r_[np.zeros(3),speed_from_pitch(52)],dt,32,method=method)
            err=np.linalg.norm(path[:,:3]-exact_uniform(t,52),axis=1)
            drift=float(np.max(abs(np.sum(path[:,3:]**2,axis=1)-1)))
            uniform.append({"method":method,"dt":dt,"position_rmse":float(np.sqrt(np.mean(err*err))),
                            "max_relative_energy_drift":drift})
    states=[]
    for mirror in (0,.015,.035,.055):
        for pitch in (15,30,45,60,75):
            t,p,escape=integrate(np.r_[np.zeros(3),speed_from_pitch(pitch)],.08,64,mirror=mirror,boundary=7)
            cutoff=1/(1+49*mirror)
            states.append({"mirror":mirror,"pitch":pitch,"escaped":escape,
                           "adiabatic_mirror_prediction":bool(np.sin(np.deg2rad(pitch))**2>cutoff),
                           "time":t[::2].tolist(),"path":p[::2,:3].tolist(),
                           "peak_abs_z":float(np.max(abs(p[:,2])))})
    payload={"uniform":uniform,"states":states,"boundary":7,"time_cap":64}
    for d in ("frontend","results","figures"):
        (ROOT/d).mkdir(exist_ok=True)
    for name in ("frontend/results.json","results/summary.json"):
        (ROOT/name).write_text(json.dumps(payload,separators=(",",":"))+"\n")
    fig,ax=plt.subplots(1,2,figsize=(9.4,3.65),layout="constrained")
    for method in solvers:
        rows=[r for r in uniform if r["method"]==method]
        ax[0].loglog([r["dt"] for r in rows],[r["position_rmse"] for r in rows],"o-",label=method)
    for pitch in (15,45,75):
        state=next(s for s in states if s["mirror"]==.035 and s["pitch"]==pitch)
        ax[1].plot(state["time"],[p[2] for p in state["path"]],label=f"{pitch}°")
    ax[1].axhline(7,color=".5",linestyle=":")
    ax[1].axhline(-7,color=".5",linestyle=":")
    ax[0].set(xlabel="Dimensionless step",ylabel="Position RMSE versus exact helix")
    ax[1].set(xlabel="Dimensionless time",ylabel="Axial position z",title="Magnetic mirror example")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=.24)
    fig.savefig(ROOT/"figures"/"particle-validation.png",dpi=180)
    plt.close(fig)
    print([(r["method"],r["max_relative_energy_drift"]) for r in uniform if r["dt"]==.08])


if __name__=="__main__":
    main()
