"""Run a short diagnostic benchmark. Wall times are machine-specific."""
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fusionlab import integrate, speed_from_pitch

import numpy as np
state=np.r_[np.zeros(3),speed_from_pitch(45)]
for method in ("Euler","RK4","Boris"):
    start=perf_counter()
    _,path,_=integrate(state,.04,12,method=method)
    print(method,len(path),max(abs(np.sum(path[:,3:]**2,axis=1)-1)),perf_counter()-start)
