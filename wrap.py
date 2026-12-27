"""Paint the input artwork back onto an SF3D model.
Usage: python3 wrap.py model.glb input.png output.glb
Needs: pip install trimesh numpy scipy pillow opencv-python-headless
Use the SAME square image SF3D was built from, on a plain light background.
"""
import sys
import trimesh,numpy as np,cv2
if len(sys.argv)!=4: sys.exit(__doc__)
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
from scipy import ndimage as nd
m=trimesh.load(sys.argv[1],force='mesh')
src=cv2.imread(sys.argv[2]);H=1024
if src is None or src.shape[0]!=src.shape[1]: sys.exit('Input must be a readable square image.')
src=cv2.resize(src,(H,H),interpolation=cv2.INTER_CUBIC)
mx=src.max(2).astype(int);mn=src.min(2).astype(int)
T=((mx-mn>18)|(mx<185)).astype(np.uint8)
T=nd.binary_fill_holes(cv2.morphologyEx(T,cv2.MORPH_OPEN,np.ones((3,3)))) 
l,n=nd.label(T);T=l==1+np.argmax(nd.sum(T,l,range(1,n+1)))
ys,xs=np.nonzero(T);tb=np.array([xs.min(),ys.min(),xs.max(),ys.max()])
C=m.bounds.mean(0);S,fid=trimesh.sample.sample_surface(m,1500000,seed=1);S=S-C
def proj(P,a,fit=None):
    q=Rot.from_euler('yxz',a[:3],degrees=True).apply(P);d=a[3]
    u=q[:,0]/(d-q[:,2]);v=-q[:,1]/(d-q[:,2])
    if fit is None:
        s=np.array([(tb[2]-tb[0])/np.ptp(u),(tb[3]-tb[1])/np.ptp(v)]).mean()
        fit=(s,(tb[0]+tb[2])/2-s*(u.max()+u.min())/2,(tb[1]+tb[3])/2-s*(v.max()+v.min())/2)
    return np.c_[u*fit[0]+fit[1],v*fit[0]+fit[2]],d-q[:,2],fit
small=S[::12];Ts=cv2.resize(T.astype(np.uint8),(256,256))>0
def loss(a):
    if not 1.3<a[3]<20: return 1
    x,_,_=proj(small,a);i=np.clip((x/4).astype(int),0,255)
    M=np.zeros((256,256),np.uint8);M[i[:,1],i[:,0]]=1
    M=cv2.morphologyEx(M,cv2.MORPH_CLOSE,np.ones((3,3)))>0
    return 1-(M&Ts).sum()/(M|Ts).sum()
g=sorted([(loss([y,p,0,4]),y,p) for y in range(0,360,10) for p in range(-30,31,10)])[:5]
best=min((minimize(loss,[y,p,0,4],method='Nelder-Mead',options={'maxiter':600,'initial_simplex':np.array([y,p,0,4])+np.vstack([np.zeros(4),np.diag([10,10,6,1.5])])}) for _,y,p in g),key=lambda r:r.fun)
a=best.x;print('pose',a.round(1),'IoU',round(1-best.fun,3))
x,dep,fit=proj(S,a)
i=np.clip(x.astype(int),0,H-1);Z=np.full((H,H),1e9);np.minimum.at(Z,(i[:,1],i[:,0]),dep)
o=np.argsort(-dep)
tex=cv2.cvtColor(np.array(m.visual.material.baseColorTexture.convert('RGB')),cv2.COLOR_RGB2BGR)
R=2048;tex=cv2.resize(tex,(R,R),interpolation=cv2.INTER_CUBIC)
# UV-space rasterise
pos=np.zeros((R,R,3));nor=np.zeros((R,R,3));cov=np.zeros((R,R),bool)
uv=m.visual.uv*[R-1,-(R-1)]+[0,R-1]
for f,fn in zip(m.faces,m.face_normals):
    t=uv[f];lo=np.floor(t.min(0)).astype(int);hi=np.ceil(t.max(0)).astype(int)
    gx,gy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
    A=np.c_[t[1]-t[0],t[2]-t[0]]
    if abs(np.linalg.det(A))<1e-9: continue
    b=(np.c_[gx.ravel(),gy.ravel()]-t[0])@np.linalg.inv(A).T
    k=(b[:,0]>=-.02)&(b[:,1]>=-.02)&(b.sum(1)<=1.02)
    X=gx.ravel()[k]%R;Y=gy.ravel()[k]%R;v=m.vertices[f]
    pos[Y,X]=v[0]+b[k]@np.array([v[1]-v[0],v[2]-v[0]])-C;nor[Y,X]=fn;cov[Y,X]=1
# render current texture from fitted camera, then flow-align to artwork
tc=np.clip((m.visual.uv[m.faces[fid]]*trimesh.triangles.points_to_barycentric(m.triangles[fid],S+C)[:,:,None]).sum(1),0,1)
col=tex[((1-tc[:,1])*(R-1)).astype(int),(tc[:,0]*(R-1)).astype(int)]
ren=np.full((H,H,3),240,np.uint8);ren[i[o,1],i[o,0]]=col[o];ren=cv2.medianBlur(ren,3)
gray=lambda z:cv2.createCLAHE(2,(8,8)).apply(cv2.cvtColor(z,cv2.COLOR_BGR2GRAY))
fl=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray(ren),gray(src),None)
fl=cv2.GaussianBlur(np.clip(fl,-25,25),(0,0),5)
P=pos[cov];x,dep,_=proj(P,a,fit)
j=np.clip(x.astype(int),0,H-1)
q=Rot.from_euler('yxz',a[:3],degrees=True)
view=np.array([0,0,a[3]])-q.apply(P);view/=np.linalg.norm(view,axis=1)[:,None]
face=(q.apply(nor[cov])*view).sum(1)
x2=x+fl[j[:,1],j[:,0]];k=np.clip(x2.astype(int),0,H-1)
inside=cv2.erode(T.astype(np.uint8),np.ones((5,5)))[k[:,1],k[:,0]]>0
w=np.clip((face-.15)/.35,0,1)*(dep<=Z[j[:,1],j[:,0]]+.012)*inside
new=cv2.remap(src,x2[:,0].astype(np.float32).reshape(-1,1),x2[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_CUBIC)[:,0] if len(x2)<32000 else src[k[:,1],k[:,0]]
# colour-match unseen areas to the artwork
lab=lambda z:cv2.cvtColor(z.reshape(-1,1,3).astype(np.uint8),cv2.COLOR_BGR2LAB)[:,0].astype(float)
old=lab(tex[cov]);s=w>.8;art=lab(new[s]);ref=old[s];r=old.copy()
for c in range(3): r[:,c]=(old[:,c]-ref[:,c].mean())*min(art[:,c].std()/ref[:,c].std(),1)+art[:,c].mean()
rest=cv2.cvtColor(np.clip(r,0,255).astype(np.uint8).reshape(-1,1,3),cv2.COLOR_LAB2BGR)[:,0].astype(float)
out=tex.copy();out[cov]=np.clip(rest*(1-w[:,None])+new*w[:,None],0,255)
_,(iy,ix)=nd.distance_transform_edt(~cov,return_indices=True);out=out[iy,ix]
print('painted from art: %.0f%%'%(100*(w>.5).mean()))
from PIL import Image
m.visual.material.baseColorTexture=Image.fromarray(cv2.cvtColor(out,cv2.COLOR_BGR2RGB))
m.export(sys.argv[3])
