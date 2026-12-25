import sys,time,json,pathlib
sys.path.insert(0,'.')
from topopt.geometry import Part
from topopt import optimize, cad
mat=dict(E=2450,nu=.37,sxy=37,sz=31,rho=1.05)
def cfg(**k):
    pr=dict(nozzle=.4,walls=3,infill=100,layer=.2,build='+y',supports=True,material=mat); pr.update(k.pop('printer',{}))
    c=dict(goal='weight',mass_limit=.4,sf=2,balance=.5,mode='free',axis='y',resolution='draft',device='auto',printer=pr); c.update(k); return c
setup=dict(fixtures=[dict(name='F',faces=[5,6,9,10],lock=[1,1,1],keep=2.5)],loads=[dict(name='L',type='force',faces=[8],value=300,direction=[0,0,-1],case=1,keep=2.5)])
def go(name,c,part='samples/wall_bracket.step',setup=setup,quiet=True):
    p=Part(part); out=pathlib.Path('data/test')/name; out.mkdir(parents=True,exist_ok=True)
    fr=[]
    def emit(d):
        if d['type']=='iter' and quiet and d['it']%10: return
        print({k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()},flush=True)
    optimize.run(p,setup,c,emit,lambda i,V,T,u:fr.append(len(T)),lambda:0,out)
    s=cad.read_step(out/'result.step'); print(name,'STEP valid',cad.valid(s),'vol',cad.volume(s),'faces',len(cad.faces(s)),{f.name:f.stat().st_size//1024 for f in out.iterdir()},'frames',len(fr))
if __name__=='__main__':
    which=sys.argv[1]
    go(which,{'w':cfg(),'s':cfg(goal='strength',mass_limit=.35),'c':cfg(goal='combined'),'ex':cfg(mode='extrude'),'oh':cfg(printer=dict(supports=False)),'cpu':cfg(device='cpu')}[which])
