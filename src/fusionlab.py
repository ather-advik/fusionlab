"""Dimensionless single-particle motion in prescribed static fields."""
import numpy as np


def magnetic(position, mirror):
    x,y,z = position
    return np.array([-mirror*x*z,-mirror*y*z,1+mirror*z*z])


def speed_from_pitch(pitch):
    angle = np.deg2rad(pitch)
    return np.array([np.sin(angle),0.,np.cos(angle)])


def derivative(state, mirror, electric):
    r,v=state[:3],state[3:]
    return np.r_[v,electric+np.cross(v,magnetic(r,mirror))]


def push(state, dt, mirror=0., method="Boris", electric=(0,0,0)):
    electric=np.asarray(electric,dtype=float)
    if method=="Boris":
        # Drift–rotate–drift with electric half-kicks, B at the spatial midpoint.
        half=state[:3]+.5*dt*state[3:]
        u=state[3:]+.5*dt*electric
        t=.5*dt*magnetic(half,mirror)
        s=2*t/(1+t@t)
        v=u+np.cross(u+np.cross(u,t),s)+.5*dt*electric
        return np.r_[half+.5*dt*v,v]
    a=derivative(state,mirror,electric)
    if method=="Euler":
        return state+dt*a
    if method=="RK4":
        b=derivative(state+dt*a/2,mirror,electric)
        c=derivative(state+dt*b/2,mirror,electric)
        d=derivative(state+dt*c,mirror,electric)
        return state+dt*(a+2*b+2*c+d)/6
    raise ValueError("unknown integrator")


def integrate(initial, dt, duration, mirror=0., method="Boris", electric=(0,0,0), boundary=None):
    if not (0<dt<=1 and dt<=duration and duration/dt<=60000 and mirror>=0):
        raise ValueError("unsupported duration, field or step")
    count=int(np.floor(duration/dt+1e-9))
    path=np.empty((count+1,6))
    path[0]=initial
    for i in range(count):
        path[i+1]=push(path[i],dt,mirror,method,electric)
        if boundary is not None and abs(path[i+1,2])>=boundary:
            return np.arange(i+2)*dt,path[:i+2],True
    return np.arange(count+1)*dt,path,False


def exact_uniform(time,pitch):
    v=speed_from_pitch(pitch)
    time=np.asarray(time)
    return np.column_stack([v[0]*np.sin(time),v[0]*(np.cos(time)-1),v[2]*time])


def energy_balance(t, initial, heating, lifetime):
    """Toy energy stock with constant input and linear loss."""
    if lifetime<=0:
        raise ValueError("lifetime must be positive")
    steady=heating*lifetime
    return steady+(initial-steady)*np.exp(-np.asarray(t)/lifetime)
