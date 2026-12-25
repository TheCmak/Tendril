import sys,time,numpy as np
sys.path.insert(0,'.')
from topopt.fea import *
def cant(nx,ny,nz,h,E=2000.,F=10.):
    m=np.ones((nx,ny,nz),bool)
    s=Solver(m,h,.35,lambda n:np.repeat((n[:,0]==0)[:,None],3,1))
    f=np.zeros((s.n,3)); tip=np.flatnonzero(s.nodes[:,0]==nx); f[tip,2]=-F/len(tip)
    s.set_E(np.full(len(s.conn),E)); u=s.solve(f,tol=1e-7)
    L,b,t=nx*h,ny*h,nz*h; I=b*t**3/12; G=E/2.7
    th=F*L**3/3/E/I+F*L/(5/6*G*b*t)
    e=(np.einsum('gij,ej->egi',s.Bg,u[s.conn].reshape(-1,24)))/h
    sig=e@s.D*E
    print((nx,ny,nz),'tip',-u[tip,2].mean(),'theory',th,'its',s.iters,'max sxx',sig[...,0].max(),'theory',6*F*L/b/t/t)
cant(40,4,2,1.); cant(40,4,4,1.); cant(80,8,8,.5)
if len(sys.argv)>1:
    rng=np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    m=np.ones((128,64,32),bool)
    t=time.time(); s=Solver(m,1.,.35,lambda n:np.repeat((n[:,0]==0)[:,None],3,1)); print('setup',time.time()-t,s.n,[l.n for l in s.levels])
    f=np.zeros((s.n,3)); f[s.nodes[:,0]==128,2]=-1
    g=gaussian_filter(rng.standard_normal(m.shape),2.5)
    for nm,rho in(('solid',np.ones(m.sum())),('mid',np.full(m.sum(),.3)),('random',(g>np.quantile(g,.55)).ravel().astype(float))):
        for k in range(2):
            t=time.time(); s.set_E(2000*(1e-6+rho**3)); a=time.time(); s.solve(f,tol=1e-4); print(nm,'setE',round(a-t,2),'solve',round(time.time()-a,2),'its',s.iters,s.res)
