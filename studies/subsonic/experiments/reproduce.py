from pathlib import Path
import numpy as np
from movingmesh.problems import rotating_flow as d
from movingmesh import cylindrical as c
from movingmesh.cgm import GAMMA, potential, Flow
D=Path("output/subsonic")
p=D/"experiments/failed_mix0625_fine/n256_cap3072/rs0.1"
out=D/"experiments/failure"
out.mkdir(parents=True, exist_ok=True)
z=np.load(p/"half_orbit_13.npz")
h=np.genfromtxt(p/"history.csv",delimiter=',',names=True)
n=int(h["step"][64*13])
t=float(z["time"])
m,U=c.Mesh.sphere(z["points"],100.,int(z["segments"])),z["U"]
f=Flow(.1)
r=0
while n<36500:
 dt=c.timestep(m,U,GAMMA,potential=potential)
 if n%50==0:print(n,t,dt,flush=True)
 for retry in range(10):
  try:
   new,V,*_=d.advance(f,m,U,dt)
   break
  except FloatingPointError as err:
   tb=err.__traceback__
   while tb.tb_next:tb=tb.tb_next
   g=tb.tb_frame.f_locals
   print("failed",n,t,dt,retry,err,flush=True)
   if 'cell' in g:
    j=g['cell'];print("cell",j,'r,z old',m.centroid[j],'new',g['mesh'].centroid[j],'heat, pool',g['heat'][j],g['pool'],'mass, L, E',U[j], 'bad cells',g['bad'].sum(),flush=True)
   if retry==0:
    np.savez(out/f"step_{n}.npz",points=m.points,U=U,t=t,n=n,dt=dt)
   if retry==9:raise
   dt*=.5
 m,U=new,V
 t+=dt;n+=1
 if n%5==0:m,U,*_=d.refine(f,m,U,256,3072,thermal_weight=1/16)
