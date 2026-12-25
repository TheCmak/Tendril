import sys; sys.path[:0]=['.','tests']
import numpy as np, manifold3d as mf, struct, copy
from run_case import go,cfg,setup
from topopt.geometry import Part
def load(p):
    b=open(p,'rb').read(); n=struct.unpack('<I',b[80:84])[0]
    a=np.frombuffer(b[84:],dtype=[('n','<f4',3),('v','<f4',(3,3)),('a','<u2')],count=n)['v'].reshape(-1,3)
    v,i=np.unique(a,axis=0,return_inverse=True); return mf.Manifold(mf.Mesh(v.astype(np.float32),i.reshape(-1,3).astype(np.uint32)))
def asym(m,ax,p):
    n=[0,0,0]; n[ax]=1; t=[0,0,0]; t[ax]=2*p; q=m.mirror(n).translate(t)
    return ((m-q).volume()+(q-m).volume())/m.volume()
P=Part('samples/wall_bracket.step'); print('bounds',P.bounds.tolist())
# deliberately lopsided load: sideways push plus down
side=copy.deepcopy(setup); side['loads'].append(dict(name='S',type='force',faces=[8],value=120,direction=[0,1,0],case=1,keep=0))
y=float(P.bounds[:,1].mean())
for name,c,sy in (('plain',cfg(),None),('sym',cfg(),{'x':None,'y':y,'z':None}),('off',cfg(),{'y':y+.9}),('exz',cfg(mode='extrude'),{'z':float(P.bounds[:,2].mean())}),('up',cfg(printer=dict(supports=False)),{'y':y})):
    if len(sys.argv)>1 and name not in sys.argv[1:]: continue
    s=copy.deepcopy(side); s['symmetry']=sy or {}
    go(name,c,setup=s); m=load(f'data/test/{name}/result.stl')
    for a,p in ({'y':y} if not sy else sy).items():
        if p is not None: print('>>>',name,a,p,'asymmetry %.3f%%  part itself %.3f%%'%(100*asym(m,'xyz'.index(a),p),100*asym(P.manifold(),'xyz'.index(a),p)),str(m.status()))
