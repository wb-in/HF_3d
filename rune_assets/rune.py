import trimesh,numpy as np
from trimesh.creation import extrude_polygon,cylinder,box,icosphere,torus
from trimesh.visual.material import PBRMaterial as M
from shapely.geometry import Polygon,LineString
def mat(c,met=0,ro=.8,em=None): return M(baseColorFactor=c+[255],metallicFactor=met,roughnessFactor=ro,emissiveFactor=em)
IRON=mat([112,120,134],.7,.45);GOLD=mat([190,150,70],.8,.4);WOOD=mat([100,66,44]);LEATHER=mat([62,40,32])
RUNE=mat([110,224,255],0,.3,[.3,.8,1.0]);STONE=mat([96,104,124]);DARK=mat([58,66,86])
def c(m,x): x.visual=trimesh.visual.TextureVisuals(material=m);return x
def B(m,size,pos): x=box(size);x.apply_translation(pos);return c(m,x)
def rod(m,a,b,r,n=10): return c(m,cylinder(r,segment=[a,b],sections=n))
def plate(m,pts,t,z=0): x=extrude_polygon(Polygon(pts),t);x.apply_translation([0,0,z-t/2]);return c(m,x)
def line(m,pts,w,t,z=0): x=extrude_polygon(LineString(pts).buffer(w/2,cap_style=2,join_style=2),t);x.apply_translation([0,0,z-t/2]);return c(m,x)
def both(pts,w,t): return [line(RUNE,pts,w,.01,s*(t/2+.004)) for s in(1,-1)]
def ball(m,p,s): x=icosphere(1,1);x.apply_scale(s);x.apply_translation(p);return c(m,x)
def wraps(y0,y1,r): return [rod(LEATHER,[0,y0,0],[0,y1,0],r*1.15)]+[rod(GOLD,[0,y,0],[0,y+.015,0],r*1.25) for y in np.arange(y0,y1,.07)]
A={}
A['spear']=[rod(WOOD,[0,0,0],[0,1.6,0],.025),plate(IRON,[(0,2.05),(.11,1.78),(.04,1.6),(-.04,1.6),(-.11,1.78)],.035),plate(GOLD,[(-.14,1.66),(0,1.6),(.14,1.66),(0,1.54)],.06),ball(GOLD,[0,-.02,0],.04)]+wraps(.55,.9,.025)+both([(0,1.68),(0,1.92),(.035,1.86)],.014,.035)
limb=[(.28*np.cos(a)-.2,.75*np.sin(a)) for a in np.linspace(-1.35,1.35,24)]
A['bow']=[line(WOOD,limb,.055,.05),line(RUNE,[limb[0],limb[-1]],.008,.008),B(GOLD,[.085,.24,.08],[.08,0,0])]+[ball(GOLD,[x,y,0],.04) for x,y in(limb[0],limb[-1])]+both(limb[3:8],.012,.05)+both(limb[16:21],.012,.05)
A['staff']=[rod(WOOD,[0,0,0],[0,1.45,0],.032),line(GOLD,[(0,1.45),(-.17,1.58),(-.18,1.74),(-.08,1.86)],.045,.05),line(GOLD,[(0,1.45),(.17,1.58),(.18,1.74),(.08,1.86)],.045,.05),ball(RUNE,[0,1.67,0],[.09,.15,.09]),rod(GOLD,[0,1.42,0],[0,1.49,0],.055),rod(GOLD,[0,-.03,0],[0,.08,0],.045)]+wraps(.7,1.0,.032)
A['dagger']=[plate(IRON,[(0,.66),(.07,.5),(.055,.04),(-.055,.04),(-.07,.5)],.028),B(GOLD,[.28,.05,.07],[0,.02,0]),rod(LEATHER,[0,-.22,0],[0,0,0],.028),ball(GOLD,[0,-.25,0],.045)]+both([(0,.1),(0,.45),(.03,.4)],.012,.028)
A['hammer']=[rod(WOOD,[0,0,0],[0,1.05,0],.035),plate(IRON,[(-.3,1.02),(.3,1.02),(.34,1.08),(.34,1.34),(.3,1.4),(-.3,1.4),(-.34,1.34),(-.34,1.08)],.24),B(GOLD,[.14,.42,.27],[0,1.21,0]),B(IRON,[.09,.07,.09],[0,0,0])]+wraps(.08,.45,.035)+both([(0,1.09),(0,1.33),(.05,1.27),(0,1.22)],.018,.27)+both([(-.22,1.12),(-.22,1.3),(-.16,1.24)],.016,.24)+both([(.22,1.12),(.22,1.3),(.16,1.24)],.016,.24)
sh=[(0,.5),(.36,.36),(.36,-.05),(.24,-.3),(0,-.48),(-.24,-.3),(-.36,-.05),(-.36,.36)]
A['shield']=[plate(GOLD,sh,.06),plate(DARK,[(x*.84,y*.84) for x,y in sh],.09),ball(GOLD,[0,.02,.05],[.08,.08,.05])]+both([(0,-.3),(0,.32)],.03,.09)+both([(-.16,.28),(0,.14),(.16,.28)],.03,.09)
T=[rod(DARK,[0,y,0],[0,y+.15,0],r,8) for y,r in((0,3),(.15,2.7),(.3,2.4))]
for x,z in[(-1.6,-.9),(1.6,-.9),(-1.6,.9),(1.6,.9)]:
    T+=[rod(STONE,[x,.45,z],[x,2.8,z],.22,8),B(DARK,[.6,.18,.6],[x,.54,z]),B(DARK,[.6,.18,.6],[x,2.85,z]),B(RUNE,[.06,1.1,.02],[x,1.7,z+.225])]
T+=[B(STONE,[3.9,.3,.6],[0,3.09,z]) for z in(-.9,.9)]+[B(DARK,[.6,.3,1.2],[x,3.09,0]) for x in(-1.6,1.6)]
T+=[plate(STONE,[(-1.9,3.24),(1.9,3.24),(0,4.1)],.4,.9),line(RUNE,[(-.25,3.4),(0,3.75),(.25,3.4)],.07,.02,1.11),rod(STONE,[0,.45,0],[0,1.0,0],.5,8),rod(GOLD,[0,1.0,0],[0,1.08,0],.6,8),ball(RUNE,[0,1.6,0],[.22,.38,.22])]
ring=torus(.95,.025);ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]));ring.apply_translation([0,.47,0]);T.append(c(RUNE,ring))
A['temple']=T
# export + preview
from PIL import Image,ImageDraw
sheet=Image.new('RGB',(1200,900),(34,40,54));R=trimesh.transformations.euler_matrix(.2,-.5,0,'sxyz')[:3,:3]
for i,(n,parts) in enumerate(A.items()):
    s=trimesh.Scene(parts);s.export(f'rune_assets/rune_{n}.glb')
    tri=np.vstack([p.triangles for p in parts])@R.T;col=np.vstack([np.tile(p.visual.material.baseColorFactor[:3],(len(p.faces),1)) for p in parts])
    nm=np.vstack([p.face_normals for p in parts])@R.T
    lo=tri.reshape(-1,3).min(0);hi=tri.reshape(-1,3).max(0);k=360/max(hi[:2]-lo[:2])
    im=Image.new('RGB',(600,800),(34,40,54));d=ImageDraw.Draw(im);mid=(lo+hi)/2
    W,H=(300,450) if n!='temple' else (600,450)
    im=Image.new('RGB',(W,H),(34,40,54));d=ImageDraw.Draw(im);k=min((W-30)/(hi[0]-lo[0]),(H-50)/(hi[1]-lo[1]))
    for j in np.argsort(tri[:,:,2].mean(1)):
        sh_=.45+.6*max(0,nm[j]@np.array([.4,.5,.76]))
        d.polygon([(W/2+(v[0]-mid[0])*k,H/2-(v[1]-mid[1])*k) for v in tri[j]],fill=tuple(int(min(255,q*sh_)) for q in col[j]))
    d.text((8,8),n,fill='white')
    sheet.paste(im,((i%4)*300,(i//4)*450) if n!='temple' else (600,450))
    print(n,sum(len(p.faces) for p in parts),'tris')
sheet.save('rune_assets/preview.png')
