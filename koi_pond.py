#!/usr/bin/env python3
"""Koi pond: rain passes over a lantern-lit garden, and a firefly visits a sleeping cat.

A 17.8 s seamless loop (9:16, 1080x1920, 60 fps) where every 8x8 cell is a text
character. Python, numpy and GLSL through moderngl, no 3D engine and no image files.

  1. Dusk    - five koi circle the pond, a maple leaf lands on the water.
  2. Rain    - the white flower on the far bank turns to glass as it gets wet.
  3. Visitor - the rain stops and a firefly wakes the cat. It blinks slowly.
  4. Sleep   - the firefly touches the water above the smallest koi, the flower
               dries back to white. The last frame leads into the first.

  python koi_pond.py                              # live preview
  python koi_pond.py --snap 0,6,12.4 --out snaps
  python koi_pond.py --video koi_pond.mp4         # needs ffmpeg
"""
import argparse
import os
import subprocess
import time

import moderngl
import numpy as np
import pygame

W, H, FPS = 1080, 1920, 60
CELL = 8                                # character size (px)
BPM, LOOP = 81.0, 24.0                  # every time below is in beats, the loop is 24 beats
FRAMES = round(LOOP * 60 / BPM * FPS)   # 1067
T_END = FRAMES / FPS                    # 17.78 s

EYE, AT, WIDTH = np.array((0., 13.8, 10.6)), np.array((0., 0., -1.75)), 8.5
PLANT, SCALE, TILT = np.array((-1.75, .42, -6.95)), .43, .42     # the flower on the far bank


# --------------------------------------------------------------- small helpers
def ease(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def keys(b, *k):
    """(beat, value) keyframes with smooth steps in between"""
    if b <= k[0][0]:
        return k[0][1]
    for (a, x), (c, y) in zip(k, k[1:]):
        if b <= c:
            return x + (y - x) * float(ease(a, c, b))
    return k[-1][1]


def look_at(eye, at, width):
    """view-projection matrix; width is how much is visible at the distance of `at`"""
    eye, at = np.array(eye, float), np.array(at, float)
    f = at - eye
    dist = np.linalg.norm(f)
    f /= dist
    r = np.cross(f, (0, 1, 0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = np.eye(4)
    v[0, :3], v[1, :3], v[2, :3] = r, u, -f
    v[:3, 3] = -v[:3, :3] @ eye
    sx = 2 * dist / width
    n, fa = .1, 100.
    p = np.array([[sx, 0, 0, 0], [0, sx * W / H, 0, 0],
                  [0, 0, -(fa + n) / (fa - n), -2 * fa * n / (fa - n)], [0, 0, -1, 0]])
    return tuple((p @ v).T.astype(np.float32).ravel())


# --------------------------------------------------------------- timeline (beats)
def downpour(b):
    """drizzle, downpour, silence"""
    rise = ease(.5, 6, b)
    stop = ease(12.5, 15.5, b)
    again = ease(21.5, 24, b)
    low = .12 * (1 - stop + again)
    return low + .88 * (rise - stop)


def pulse(b):
    """two soft heartbeats per bar, only while the flower is glass"""
    on = ease(7, 8.5, b) * (1 - ease(15, 16.5, b))
    k = b % 2

    def beat(x):
        return x * np.exp(1 - x) * (x > 0)
    return on * (beat(5 * k) + .6 * beat(5 * k - 2.5))


def wetness(b, hit, dry):
    """water fills the air gaps in a petal, then it dries from the rim inward"""
    wet = np.clip((b - hit) / 2.1, 0, 1)
    back = np.clip((b - dry) / 3.2, 0, 1)
    return wet * (back < 1), back * (back < 1)


def ring(b, hit):
    """each drop makes the petal nod"""
    k = np.maximum(b - hit, 0)
    return -.16 * np.exp(-1.9 * k) * np.sin(7.5 * k)


def breathe(b):
    """fast asleep: one breath every four beats"""
    k = (b / 4) % 1
    return 2 * (ease(0, .36, k) - ease(.36, .82, k)) - 1


def slow_blink(b):
    """how a cat says it trusts you"""
    look = ease(15, 16.4, b)
    shut = ease(17.5, 18.1, b)
    again = ease(18.6, 19.4, b)
    sleep = ease(19.9, 20.9, b)
    return look - shut + .7 * (again - sleep)


def lantern(b, i):
    """the lanterns flare up one by one when the rain stops"""
    t = 14.6 + .5 * i
    return 1 + .55 * (ease(t, t + 1.2, b) - ease(19.5, 23, b))


def acting(b):
    """Pose of the cat: an ear twitches, it looks at the firefly, blinks, sighs and sleeps."""
    def K(*k):
        return keys(b, *k)
    hx = K((14.4, 0), (16.3, -.035), (19.8, -.03), (21.9, 0))
    hy = K((14.4, 0), (14.8, -.012), (16.3, .115), (19.6, .10), (20.1, .115), (21.9, -.014), (22.7, 0))
    hr = K((14.5, 0), (16.4, .13), (19.8, .11), (21.6, -.03), (22.6, 0))
    turn = (K((14.8, 0), (16.4, -.045), (19.8, -.04), (21.6, 0)),
            K((14.8, 0), (16.4, .02), (19.8, .02), (21.6, 0)))
    ear_l = K((5., 0), (5.08, .75), (5.2, -.10), (5.28, .60), (5.5, -.05), (5.8, 0),
              (14., 0), (14.3, -.22), (20.3, -.14), (21.4, 0))
    ear_r = .12 * ear_l if 5 <= b <= 5.8 else K((14.15, 0), (14.5, .28), (20.3, .15), (21.5, 0))
    eye = .95 * slow_blink(b)
    peek = K((14.5, 0), (15., .28), (15.3, .24))
    tail = K((5.6, 0), (5.9, .10), (6.4, 0), (17., 0), (17.6, .13), (18.5, .02), (19., .08), (19.8, 0))
    paw = K((21.2, 0), (22., .05), (23.2, 0))
    sigh = K((20.9, 0), (21.6, 1.), (22.8, 0))
    return dict(hd=(hx, hy), hr=hr, ht=turn, er=(ear_l, -ear_r), lk=(-.8, .7), pw=paw, tl=tail,
                ey=(max(eye, peek * (b < 16)), eye if b > 15.5 else 0.),
                breath=breathe(b) * 1.25 + .5 * sigh)


# --------------------------------------------------------------- shaders: common
COMMON = """
float h11(float p){ p=fract(p*.1031); p*=p+33.33; p*=p+p; return fract(p); }
float h21(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec2 h22(vec2 p){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)); q+=dot(q,q.yzx+33.33); return fract((q.xx+q.yz)*q.zy); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
 return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p){ float a=.5,s=0.; for(int i=0;i<5;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p+7.3; a*=.5; } return s; }
float sm(float a,float b,float x){ return smoothstep(a,b,x); }
vec2 dir2(vec2 d){ float l=length(d); if(l<1e-9)return vec2(0); d/=l; return vec2(d.x*d.x-d.y*d.y,2.*d.x*d.y); }
"""

QUAD_VS = """#version 430
out vec2 uv;
void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.-1.,0,1); }"""

BLUR_FS = """#version 430
in vec2 uv; out vec4 o; uniform sampler2D src; uniform vec2 d; uniform float th;
void main(){
 vec3 s=vec3(0); float w=0.;
 for(int i=-12;i<=12;i++){ float g=exp(-float(i*i)/60.);
  vec3 c=texture(src,uv+d*float(i)).rgb; float m=max(c.r,max(c.g,c.b));
  c=c*max(m-th,0.)/max(m,1e-4); s+=c*g; w+=g; }   // thresholding the brightness keeps the hue
 o=vec4(s/w,1); }"""

# The scene is drawn into two targets, color and direction. The direction target holds
# (cos 2a, sin 2a, density). Shape picks the character, light mostly changes its color.
FINAL_FS = """#version 430
in vec2 uv; out vec4 o;
uniform sampler2D col, ori, blm, atlas; uniform vec2 R; uniform float C, BG, GAIN, BLOOM, EXPO, HI;
""" + COMMON + """
void main(){
 vec2 px=uv*R; vec2 c=floor(px/C); vec2 f=fract(px/C);
 vec3 cc=vec3(0); vec3 d=vec3(0);
 for(int j=0;j<4;j++)for(int i=0;i<4;i++){ vec2 q=(c+(vec2(i,j)+.5)/4.)*C/R;
  cc+=texture(col,q).rgb; d+=texture(ori,q).rgb; }
 cc/=16.; d/=16.;
 float str=length(d.xy); float den=clamp(d.z,0.,1.);
 float row,colm;
 if(str>.30 && den>.14){ float a=atan(d.y,d.x)*.5; colm=mod(floor(a/3.14159265*4.+.5),4.); row=den>.58?1.:0.; }
 else { colm=floor(clamp(den,0.,.999)*6.); row=2.; }
 float g=texture(atlas,(vec2(colm,row)+vec2(f.x,1.-f.y))/vec2(6.,3.)).r;
 vec3 hi=texture(col,uv).rgb;
 vec3 base=mix(cc,hi,HI);
 vec3 x=base*(BG+GAIN*g)+texture(blm,uv).rgb*BLOOM;
 x=1.-exp(-x*EXPO);
 x=pow(x,vec3(1./2.2));
 x+=(h21(px+.5)-.5)/170.;
 o=vec4(x,1);
}"""

# --------------------------------------------------------------- shaders: pond
# distance field of the garden; materials: 1 soil, 2 stone, 3 lantern paper, 4 wood, 7 bushes
WORLD = """
uniform vec4 boat[3]; uniform vec4 ev[6]; uniform float lp, rain, dusk, breath; uniform vec3 eye; uniform vec4 lamps;
const vec3 LAN=vec3(2.05,2.15,-7.5);
float smin(float a,float b,float k){ float h=clamp(.5+.5*(b-a)/k,0.,1.); return mix(b,a,h)-k*h*(1.-h); }
float box(vec3 p,vec3 b,float r){ vec3 q=abs(p)-b+r; return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r; }
float ell3(vec3 p,vec3 r){ float k=length(p/r); return (k-1.)*min(r.x,min(r.y,r.z))*.9; }
mat2 rot(float a){ float c=cos(a),s=sin(a); return mat2(c,-s,s,c); }
float ground(vec2 q){
 float t=-6.1+.45*sin(q.x*.8+1.)+.25*sin(q.x*1.9)-q.y; t=max(t,-(q.x+4.55+.35*sin(q.y*.9)));
 t=max(t,q.x-4.75-.35*sin(q.y*.8+2.));
 return -.9+1.35*sm(-.7,1.1,t)+.5*sm(2.,7.,t)+.16*(fbm(q*1.1)-.5); }
float stone(vec3 p,vec2 c,vec3 r,float s){ p.xz-=c; p.xz*=rot(s*2.); return ell3(p+.05*sin(p.zxy*4.+s*9.),r); }
vec2 U(vec2 a,vec2 b){ return a.x<b.x?a:b; }
vec2 map(vec3 p){
 vec2 r=vec2((p.y-ground(p.xz))*.62,1.);
 if(p.z<-8.6){ float b=1e3; for(int i=0;i<6;i++){ float f=float(i); vec3 c=vec3(-6.5+2.6*f+.6*sin(f*3.),.7,-11.2-1.3*h11(f+2.));
   b=min(b,length((p-c)*vec3(1.,1.15,1.))-1.35-.35*h11(f)); }
  r=U(r,vec2((b+.22*sin(p.x*5.)*sin(p.y*6.)*sin(p.z*5.))*.6,7.)); }
 float st=1e3;
 if(p.y<1.1){ st=min(st,max(stone(p,vec2(2.85,.55),vec3(.84,.34,.66),.3),p.y-.17));
  st=min(st,max(stone(p,vec2(3.2,-1.45),vec3(.78,.32,.62),.9),p.y-.14));
  st=min(st,max(stone(p,vec2(2.75,-3.45),vec3(.74,.34,.60),1.7),p.y-.18));
  st=min(st,max(stone(p,vec2(3.2,-5.2),vec3(.66,.32,.54),2.2),p.y-.15));
  st=min(st,stone(p,vec2(-4.3,-5.2),vec3(.85,.62,.7),1.1)); st=min(st,stone(p,vec2(-3.1,-6.15),vec3(.6,.40,.5),2.));
  st=min(st,stone(p,vec2(.55,-6.2),vec3(.72,.42,.5),.5));
  st=min(st,stone(p,vec2(4.65,-3.3),vec3(.6,.5,.75),.2)); st=min(st,stone(p,vec2(-4.45,-.9),vec3(.55,.5,.85),1.9));
  st=min(st,stone(p,vec2(4.6,1.6),vec3(.55,.55,.7),2.6)); }
 vec3 q=p-vec3(LAN.x,.45,LAN.z); if(dot(q.xz,q.xz)>=3.) r=U(r,vec2(length(q.xz)-1.5,2.)); else { q.xz*=rot(.06);
  float l=box(q-vec3(0,.12,0),vec3(.62,.16,.62),.06); l=min(l,max(length(q.xz)-.20-.06*sm(.5,.2,q.y),abs(q.y-.70)-.6));
  l=min(l,box(q-vec3(0,1.32,0),vec3(.50,.10,.50),.04));
  float ch=box(q-vec3(0,1.72,0),vec3(.40,.34,.40),.03);
  float wi=min(box(q-vec3(0,1.72,0),vec3(.29,.28,.6),.02),box(q-vec3(0,1.72,0),vec3(.6,.28,.29),.02));
  r=U(r,vec2(box(q-vec3(0,1.72,0),vec3(.36,.31,.36),.02),3.)); l=min(l,max(ch,-wi));
  float k=q.y-2.06; float roof=max(max(abs(q.x),abs(q.z))-mix(.56,.10,clamp(k/.36,0.,1.))-.03*sm(.1,0.,k),max(-k,k-.36))*.7;
  l=min(l,roof); l=min(l,length(q-vec3(0,2.50,0))-.11); st=min(st,l); }
 r=U(r,vec2(st,2.));
 for(int i=0;i<3;i++){ vec3 b=p-vec3(boat[i].x,boat[i].w,boat[i].y); if(dot(b,b)>=1.2) r=U(r,vec2(length(b)-.92,4.)); else {
   b.xz*=rot(boat[i].z); vec2 ab=abs(b.xz); r=U(r,vec2(box(b-vec3(0,.71,0),vec3(.27,.035,.27),.02),4.));
   r=U(r,vec2(box(vec3(ab.x-.215,b.y-.36,ab.y-.215),vec3(.028,.33,.028),.01),4.));
   r=U(r,vec2(box(b-vec3(0,.03,0),vec3(.36,.05,.36),.03),4.)); r=U(r,vec2(box(b-vec3(0,.36,0),vec3(.21,.31,.21),.03),3.)); } }
 if(p.z>2.6){ r=U(r,vec2(box(p-vec3(0,.28,6.4),vec3(9.,.14,3.2),.04),4.));
 }
 return r; }
vec3 nrm(vec3 p){
 vec2 e=vec2(.004,0.);
 return normalize(vec3(map(p+e.xyy).x-map(p-e.xyy).x,map(p+e.yxy).x-map(p-e.yxy).x,map(p+e.yyx).x-map(p-e.yyx).x)); }
vec3 skyc(){ float b=lp*24.; vec3 A=vec3(.56,.27,.22),B=vec3(.17,.17,.30),C=vec3(.030,.105,.25),D=vec3(.26,.24,.37);
 vec3 c=mix(A,B,sm(2.,6.,b)); c=mix(c,C,sm(6.,10.,b)); c=mix(c,D,sm(13.,17.,b)); return mix(c,A,sm(19.,23.5,b)); }
// warm lanterns + sky light
vec3 lit(vec3 p,vec3 n,float wrap){ vec3 s=skyc()*(.30+.55*max(0.,.5+.5*n.y))*1.15; vec3 w=vec3(1.,.50,.17);
 vec3 d=LAN+vec3(0,-.1,.7)-p; float r2=dot(d,d); s+=w*7.6*lamps.w*max(0.,(dot(n,d)/sqrt(r2)+wrap)/(1.+wrap))/(1.2+r2);
 for(int i=0;i<3;i++){ d=vec3(boat[i].x,.55,boat[i].y)-p; r2=dot(d,d);
  s+=w*3.0*lamps[i]*max(0.,(dot(n,d)/sqrt(r2)+wrap)/(1.+wrap))/(.5+r2); }
 d=vec3(-4.2,2.6,6.2)-p; r2=dot(d,d); s+=vec3(1.,.55,.24)*4.6*max(0.,(dot(n,d)/sqrt(r2)+wrap)/(1.+wrap))/(1.5+r2); return s; }
"""

# pond floor: pebbles, moss, depth
BED_FS = """#version 430
in vec2 uv; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform mat4 iVP;
""" + COMMON + WORLD + """
void main(){ vec4 a=iVP*vec4(uv*2.-1.,1,1); vec3 rd=normalize(a.xyz/a.w-eye); vec3 p=eye+rd*((-1.35-eye.y)/rd.y); vec2 q=p.xz;
 vec2 g=q*2.1,i=floor(g),f=fract(g); float m=9.,id=0.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
  vec2 c=vec2(x,y)+.15+.7*h22(i+vec2(x,y))-f; float k=length(c*vec2(1.,1.2))/(.55+.45*h21(i+vec2(x,y)+7.)); if(k<m){ m=k;
   id=h21(i+vec2(x,y)+3.); } }
 float peb=sm(.85,.35,m);
 vec3 c=mix(vec3(.010,.022,.040),vec3(.040,.075,.095)*(.6+.9*id),peb*(.35+.65*sm(.35,.65,fbm(q*.45+3.))));
 c=mix(c,vec3(.020,.070,.055),sm(.50,.68,fbm(q*.8+9.))*.7); c*=.55+.9*lit(vec3(q.x,-.3,q.y),vec3(0,1,0),.4);
 o=vec4(c,1); d=vec4(0,0,.10+.16*peb,1); }
"""

# the garden and the water surface: ripples, refraction, reflections of the lanterns
SCENE_FS = """#version 430
in vec2 uv; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform mat4 iVP, VP; uniform sampler2D uw, uwo;
""" + COMMON + WORLD + """
vec2 scr(vec3 p,vec3 v){ vec4 a=VP*vec4(p,1),b=VP*vec4(p+v*.02,1); return (b.xy/b.w-a.xy/a.w)*vec2(1080.,1920.); }
// surface slope: slow waves + rain rings + event rings
vec3 surf(vec2 q){ float t=6.2831853*lp; vec2 g=vec2(0);
 g+=vec2(1.,.4)*.020*cos(q.x*1.3+q.y*.6+3.*t)+vec2(-.5,1.)*.018*cos(-q.x*.9+q.y*2.1-5.*t+1.)+vec2(.8,
    1.)*.012*cos(q.x*3.1+q.y*3.7+8.*t)+vec2(-1.,.3)*.010*cos(q.x*5.3-q.y*2.+11.*t);
 float hi=0.; vec2 c=q*.95,i=floor(c); for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 n=i+vec2(x,y);
  float ph=lp*13.+h21(n+.5)*13.; float k=mod(floor(ph),13.); float a=fract(ph);
  float on=sm(0.,.10,.80*rain-h21(n*1.3+k*7.1))*sm(0.,.10,a); if(on>0.){ vec2 v=c-(n+.2+.6*h22(n+k*3.7)); float r=length(v);
   float w=(r-a*(.45+.35*h21(n+k)))/.055; float e=exp(-w*w)*(1.-a)*(1.-a)*on; g+=v/(r+.01)*e*.20*sign(w+.001); hi+=e; } }
 for(int j=0;j<6;j++){ if(ev[j].w<=0.)continue; vec2 v=q-ev[j].xy; float r=length(v); for(int k=0;k<3;k++){
   float w=(r-ev[j].z*.85+float(k)*.26)/.085; float e=exp(-w*w)*ev[j].w*(1.-.28*float(k))*step(float(k)*.26,ev[j].z*.85);
   g+=v/(r+.01)*e*.34*sign(w+.001); hi+=e; } }
 return vec3(g,hi); }
void main(){
 vec4 a=iVP*vec4(uv*2.-1.,1,1); vec3 rd=normalize(a.xyz/a.w-eye); float tw=-eye.y/rd.y; float t=(5.2-eye.y)/rd.y; vec2 m=vec2(0);
 bool hit=false;
 for(int i=0;i<120;i++){ m=map(eye+rd*t); if(m.x<.0022*t*.35){ hit=true; break; } t+=m.x; if(t>tw)break; } if(t>tw)hit=false;
 vec3 p,c; float den=.2,st=0.; vec2 dr=vec2(1,0);
 if(hit){ p=eye+rd*t; vec3 n=nrm(p); float ao=clamp(.35+.65*map(p+n*.16).x/.16,0.,1.)*clamp(.45+.55*map(p+n*.5).x/.5,0.,1.);
  int k=int(m.y+.5); vec3 l=lit(p,n,.25)*ao; vec3 alb; vec3 tg=normalize(cross(n,rd)+1e-5); float q=fbm(p.xz*3.+p.y);
  if(k==1){ float tuft=vn(vec2(p.x*9.,p.z*3.)); alb=mix(vec3(.016,.040,.026),vec3(.050,.125,.055),tuft)*(.5+q);
   alb=mix(alb,vec3(.10,.075,.055),sm(.16,-.02,p.y)*.8); tg=vec3(.25*sin(p.x*3.+p.z*2.),1.,0.); den=.20+.45*tuft;
   st=.8*step(.42,tuft); c=alb*l*1.5; c*=sm(-15.,-8.5,p.z)*.9+.1; }
  else if(k==2){ alb=mix(vec3(.16,.165,.18),vec3(.30,.29,.28),q);
   alb=mix(alb,vec3(.10,.17,.08),sm(.52,.70,fbm(p.xz*1.7+4.))*sm(.2,.8,n.y)*.9);
   float wt=sm(.10,.0,p.y)*step(p.z,2.9)*step(-6.8,p.z);
   alb=mix(alb*(.75+.5*h11(floor(p.x*.9)+floor(p.z*.55)*7.)),vec3(.035,.040,.052),wt*.9); c=alb*l*1.25; den=.30+.35*q+.15*wt;
   st=.7*sm(.96,.80,n.y); c+=skyc()*rain*.10*pow(max(0.,n.y),8.)*q; }
  else if(k==3){ bool sl=p.z<-7.; float lit3=1.; for(int i=0;i<3;i++){ vec2 v=p.xz-boat[i].xy; if(dot(v,v)<.5)lit3=lamps[i]; }
   vec3 w=mix(vec3(.95,.34,.075),vec3(1.35,.72,.24),sm(.5,.0,abs(p.y-(sl?2.1:.28))));
   c=w*(sl?1.15*lamps.w:.85*lit3)*(.82+.18*vn(p.xy*14.)); if(!sl){ vec3 b=p; float e=1e3; for(int i=0;i<3;i++){
     vec2 v=p.xz-boat[i].xy; if(dot(v,v)<.4){ v*=rot(boat[i].z); v=abs(v); e=min(v.x,v.y); } } if(e>.15)c*=.22;
    if(p.y>.57)c*=.62; if(abs(p.y-.34)<.022)c*=.35; } den=.82; st=.0; }
  else if(k==4){ bool dk=p.z>2.9&&p.y>.2&&p.z<9.&&abs(p.y-.42)<.05; alb=vec3(.150,.085,.052); if(dk){ float b=(p.z-3.2)/.62;
    float id=floor(b); float gr=fbm(vec2(p.x*1.1+id*7.,p.z*11.)); alb*=(.62+.50*h11(id+3.))*(.55+.85*gr);
    alb*=.25+.75*sm(.0,.06,abs(fract(b)-.5)<.5?min(fract(b),1.-fract(b)):1.); } c=alb*l*1.15; tg=vec3(1,0,0); den=.16+.22*q;
   st=dk?.22:.5; }
  else { l+=skyc()*pow(max(0.,n.y),3.)*1.6; alb=mix(vec3(.018,.034,.026),vec3(.050,.085,.045),q);
   c=alb*l*1.1*(.35+.65*sm(-13.5,-9.,p.z)); den=.22+.3*q; st=.6; }
  dr=scr(p,tg);
 } else { p=eye+rd*tw; vec3 s=surf(p.xz); vec3 n=normalize(vec3(-s.x,1.,-s.y)); vec2 ru=uv+vec2(s.x,s.y*.7)*.055;
  vec3 u=texture(uw,ru).rgb; vec4 uo=texture(uwo,ru);
  float sh=sm(-.45,.02,ground(p.xz)); u=mix(u,vec3(.07,.075,.055)*lit(p,vec3(0,1,0),.3),sh*.8);
  vec3 R=reflect(rd,n); float fr=.05+.75*pow(1.-max(0.,dot(n,-rd)),3.);
  vec3 sk=skyc()*(.8+1.3*sm(.25,.95,R.y)+.8*sm(.0,.06,s.x+s.y*.5)); sk*=.5+.5*sm(-6.5,-2.,p.z); vec3 rf=sk*fr*.62;
  float shim=sm(.56,.74,vn(vec2(p.x*1.7+10.*s.x,p.z*7.5+18.*s.y))); vec3 w=vec3(1.,.50,.16); vec3 dl=normalize(LAN-p);
  vec3 hv=R-dl; rf+=w*1.9*lamps.w*exp(-hv.x*hv.x*260.-hv.y*hv.y*7.)*(.03+1.5*shim);
  for(int i=0;i<3;i++){ vec3 q=vec3(boat[i].x,.42,boat[i].y)-p; float r=length(q.xz*vec2(1.,1.15));
   float pool=exp(-r*r*1.05)*lamps[i]; u*=1.+vec3(2.5,1.45,.5)*pool;
   rf+=w*lamps[i]*(.15*pool+.18*exp(-r*2.3)+1.0*exp(-25.*(p.x-boat[i].x+s.x*3.)*(p.x-boat[i].x+s.x*3.)-1.82*(p.z-boat[i].y-.70)*(p.z-boat[i].y-.70))*(.04+1.5*shim));
  }
  float ca=pow(1.-abs(2.*vn(p.xz*2.1+vec2(.35*cos(6.283*lp),.35*sin(6.283*lp)))-1.),7.);
  c=u*(1.+.55*ca)+rf+mix(vec3(.30,.46,.66),vec3(.75,.50,.42),dusk)*s.z*.26; { vec2 v=p.xz-ev[5].xy; float r=length(v);
   c+=vec3(1.,.55,.18)*ev[5].w*(.9*exp(-pow((r-ev[5].z*.85)/.11,2.))+.5*exp(-r*r*2.2)*exp(-ev[5].z*1.2)); }
  c*=1.-.86*sm(2.25,3.05,p.z); c*=.55+.45*sm(.0,.30,map(p+vec3(0,.02,0)).x);
  float gl=clamp(s.z*1.1+3.*dot(rf,vec3(.33)),0.,1.); den=max(uo.z,.12+.55*gl); vec2 ed=vec2(-s.y,s.x);
  vec2 wd=dir2(scr(p,vec3(1.,0.,.12))); if(s.z>.12) wd=dir2(scr(p,vec3(ed.x,0.,ed.y)));
  vec2 dd=mix(uo.xy,wd*.8,sm(.16,.40,gl)*(1.-sm(.3,.6,length(uo.xy))*.8)); vec4 cp=VP*vec4(p,1); gl_FragDepth=cp.z/cp.w*.5+.5;
  o=vec4(c,1); d=vec4(dd,den,1); return; }
 vec4 cp=VP*vec4(p,1); gl_FragDepth=cp.z/cp.w*.5+.5; o=vec4(c,1); d=vec4(dir2(dr)*st,clamp(den,0.,1.),1); }
"""

# falling rain; every streak falls a whole number of cells per loop, so there is no seam
RAIN_FS = """#version 430
in vec2 uv; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform float rain, lp, halo;
""" + COMMON + """
void main(){
 vec2 p=uv*vec2(1.,16./9.); float R=0.; for(int k=0;k<2;k++){ float z=40.+26.*float(k); vec2 q=vec2(p.x+p.y*.05,p.y)*z;
  float ix=floor(q.x); float M=112.-22.*float(k);
  float y=q.y/(8.+3.*float(k))+lp*M+h11(ix+float(k)*51.)*37.; float id=h21(vec2(ix,mod(floor(y),M)+float(k)*17.));
  float on=sm(1.-.13*rain,1.-.13*rain+.02,id); float fy=fract(y);
  R+=on*sm(0.,.4,fy)*(1.-sm(.46,.52,fy))*(1.-sm(.10,.26,abs(fract(q.x)-.5))); }
 float a=R*.26*sm(.225,.30,uv.y); vec2 hq=(uv-vec2(.305,.898))*vec2(1.,16./9.);
 o=vec4(vec3(.50,.66,.85)*a+vec3(.022,.085,.125)*halo*exp(-dot(hq,hq)*46.),a*.35); d=vec4(0); }
"""

# --------------------------------------------------------------- shaders: koi
KOI_VS = """#version 430
in vec3 p,n,d; in vec2 uv_; in vec2 k_; uniform mat4 VP; uniform float shade; out vec3 wp,nn; out vec2 q,kd,sd;
void main(){
 vec3 p=p; if(shade>.5)p=vec3(p.x+.35,-1.30,p.z-.25); wp=p; nn=n; q=uv_; kd=k_; gl_Position=VP*vec4(p,1);
 vec4 a=VP*vec4(p+d*.02,1);
 sd=(a.xy/a.w-gl_Position.xy/gl_Position.w)*vec2(1080.,1920.); }
"""

KOI_FS = """#version 430
in vec3 wp,nn; in vec2 q,kd,sd; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform vec3 eye;
uniform float beat, shade; uniform vec3 amb; uniform vec4 boat[3], lamps;
""" + COMMON + """
vec3 coat(float u,vec2 m,float c,out float patch_){ patch_=0.;
 vec3 white=vec3(1.10,1.0,.90), red=vec3(1.30,.26,.045), gold=vec3(1.25,.62,.11);
 if(c>.5&&c<1.5){ patch_=.5; return mix(gold,vec3(1.30,.86,.36),sm(.25,.0,u)+.35*fbm(m*3.)); }
 if(c>1.5&&c<2.5){ float r=length(vec2((u-.085)*9.,m.y*11.)); patch_=1.-sm(.36,.46,r+.12*vn(m*18.));
  return mix(white,red,patch_); }
 if(c>2.5){ patch_=sm(-.1,.1,sin(u*19.)+1.8*(fbm(vec2(u*9.,m.y*20.)+c*3.)-.5));
  return c>3.5?mix(red*1.05,vec3(1.30,.50,.12),patch_*.6):mix(vec3(.085,.095,.13),vec3(1.2,.52,.12),patch_*.8); }
 patch_=sm(-.05,.10,sin(u*15.5-.35)-.15+1.5*(fbm(vec2(u*7.,m.y*16.)+vec2(2.3,5.1))-.5))*sm(.015,.04,u);
 return mix(white,red,patch_); }
void main(){ vec3 V=normalize(eye-wp),N=normalize(nn); N*=sign(dot(N,V)+1e-5); vec3 L=normalize(vec3(-.55,.95,.45));
 float dif=.5+.5*dot(N,L), fr=pow(1.-abs(dot(N,V)),2.5); float pt; vec3 c; float den,a=1.;
 if(kd.x<.05){ float u=q.x; vec2 m=vec2(u,cos(q.y)*.10); c=coat(u,m,kd.y,pt);
  vec2 g=vec2(u*38.,q.y*4.2); g.x+=.5*mod(floor(g.y),2.); vec2 f=fract(g)-.5;
  float sc=sm(.30,.52,length(f*vec2(1.,.9)+vec2(.12,0.)))*sm(.17,.24,u)*(1.-sm(.90,1.,u));
  float gill=exp(-pow((u-.175-.02*abs(cos(q.y)))/.007,2.))*.45;
  c*=(.20+.95*dif*dif)*(1.-.10*sc-gill); c*=1.-.45*sm(.2,-.9,sin(q.y));
  float ey=length(vec2((u-.060)*26.,(abs(cos(q.y))-.80)*3.6))+step(sin(q.y),0.)*9.; c=mix(c,vec3(.015),1.-sm(.28,.40,ey));
  c+=vec3(.9,.95,1.)*pow(max(dot(N,normalize(L+V)),0.),40.)*.55+vec3(.12,.36,.50)*fr*.8; den=.50+.35*dif-.12*pt;
 } else{ float r=q.x; c=coat(.9,vec2(.5,.02),kd.y,pt); if(kd.y<.5) c=mix(vec3(1.1,.95,.85),vec3(1.25,.42,.14),.55*(1.-r));
  if(kd.y>1.5) c=vec3(1.05,1.,.98);
  float ray=.5+.5*sin(q.y*44.+sin(r*5.)*.6); float edge=sm(1.,.86,r)*sm(0.,.05,q.y)*sm(1.,.95,q.y);
  a=mix(.74,.26,r)*(.50+.5*ray)*edge; c*=(.34+.62*dif)*(.65+.55*ray); c+=vec3(.14,.36,.48)*fr*.35; den=.42+.35*ray; }
 c*=1.08+.10*beat; if(shade>.5){ o=vec4(0,0,0,.42*a); d=vec4(0,0,.06*a,a*.4); return; } vec3 wl=vec3(0); for(int i=0;i<3;i++){
  vec2 v=wp.xz-boat[i].xy; wl+=vec3(1.,.62,.28)*.95*lamps[i]*exp(-dot(v,v)*.75); }
 c=mix(c*(amb*.82+wl),vec3(.016,.040,.062),clamp(-wp.y*.42-.10,0.,.75)); o=vec4(c*a,a); d=vec4(dir2(sd)*.92*a,den*a,a); }
"""

# --------------------------------------------------------------- shaders: painted layers
# hand-drawn billboards: 0 cat, 1 cup, 2 reeds, 3 frog
PAINT_VS = """#version 430
// A: position, size; B: kind, seed, side
in vec2 g; in vec4 A,B; uniform mat4 VP; uniform vec3 eye; out vec2 q; flat out vec4 b; void main(){
 vec3 v=normalize(eye-vec3(0.,0.,-1.75)),u=cross(v,vec3(1,0,0)); q=g*1.05; b=B; vec4 m=VP*vec4(A.xyz,1),k=VP*vec4(A.xyz+u*A.w,1);
 float z=abs(k.y/k.w-m.y/m.w); gl_Position=m+vec4(g.x*z*B.z*1920./1080.,g.y*z,0.,0.)*m.w;
 if(B.x<1.5||B.x>2.5)gl_Position.z-=.0012*m.w; }
"""

PAINT_FS = """#version 430
in vec2 q; flat in vec4 b; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform float breath, dusk, lp, warm;
""" + COMMON + """
vec3 C=vec3(0); float A=0.,DEN=0.; vec2 DR=vec2(0);
void lay(float m,vec3 c,float den,vec2 dr){
 m=clamp(m,0.,1.); C=mix(C,c,m); A=max(A,m); DEN=mix(DEN,den,m); DR=mix(DR,dir2(dr)*.8*step(.01,dot(dr,dr)),m); }
float E(vec2 p,vec2 c,vec2 r){ p-=c; float k=length(p/r); return (k-1.)*min(r.x,r.y); }
float M(float d){ return sm(.018,-.018,d); }
// round volume: warm lamp from the lower left, cool sky from above
vec3 vol(vec2 p,vec2 c,vec2 r){
 vec2 n=(p-c)/r; float z=sqrt(max(0.,1.-dot(n,n))); float w=max(0.,dot(normalize(vec3(n,z+.2)),normalize(vec3(-.75,-.15,.65))));
 float s=max(0.,.45+.55*n.y);
 return warm*vec3(1.25,.90,.62)*(.16+.95*w)+mix(vec3(.10,.16,.30),vec3(.34,.22,.22),dusk)*s*.75; }
float tri(vec2 p,vec2 a,vec2 b,vec2 c){
 vec2 e0=b-a,e1=c-b,e2=a-c; float s=sign(e0.x*(c-a).y-e0.y*(c-a).x);
 return -min(min(s*(e0.x*(p-a).y-e0.y*(p-a).x)/length(e0),s*(e1.x*(p-b).y-e1.y*(p-b).x)/length(e1)),
    s*(e2.x*(p-c).y-e2.y*(p-c).x)/length(e2));
}
uniform vec2 hd,ht,er,ey,lk,fp; uniform float hr,pw,tl,fl;
void cat(vec2 p){ vec3 org=vec3(.86,.42,.15),drk=vec3(.40,.145,.045),crm=vec3(1.02,.86,.68); float br=.014*breath;
 lay(.75*sm(.16,-.12,E(p,vec2(.08,-.44),vec2(.92,.26))),vec3(.010,.007,.008),.08,vec2(0));
 vec2 c=vec2(.12,.02+br),r=vec2(.76+.4*br,.50+br); float e=E(p,c,r); vec2 n=(p-c)/r; float th=atan(n.x,n.y+.55);
 float st=sm(.35,.75,sin(th*15.+.7*sin(length(n)*6.)))*sm(.35,.62,length(n));
 lay(M(e),mix(org,drk,st*.9)*vol(p,c,r),.60-.2*st,vec2(n.x*.8,n.y+.4));
 c=vec2(.47,-.14); r=vec2(.38,.33); e=E(p,c,r);
 lay(sm(.07,.0,e)*(1.-M(e))*M(E(p,vec2(.12,.02),vec2(.74,.49)))*.75,drk*.25,.2,vec2(0)); n=(p-c)/r;
 st=sm(.4,.8,sin(n.y*9.+n.x*2.))*sm(.0,.7,n.x+.35); lay(M(e),mix(org*1.05,drk,st*.8)*vol(p,c,r),.62,vec2(n.x,n.y+.6));
 // the tail curls to the front
 float u=clamp((p.x+.22)/1.06,0.,1.); float cy=-.43-.035*sin(u*3.1)+.30*pow(max(0.,u-.72)/.28,2.);
 cy+=tl*pow(1.-clamp((p.x+.24)/.42,0.,1.),1.6); float tw=.088-.02*sm(.25,.0,u);
 float t=max(abs(p.y-cy)-tw,max(-.24-p.x,p.x-.84)); t=min(t,length(p-vec2(-.22,-.43+tl))-tw*.95);
 lay(sm(.06,.0,t)*(1.-M(t))*.7*step(p.y,-.1),drk*.2,.2,vec2(0)); st=sm(.2,.6,sin(p.x*26.)); float hi=.45+.8*sm(cy-tw,cy+tw,p.y);
 lay(M(t),mix(mix(org,drk,st*.8),crm,sm(-.06,-.12,p.x))*hi*vec3(1.1,.86,.66),.64,vec2(1,0));
 // chest, fills the gap when the head is up
 lay(M(E(p,vec2(-.40,-.27)+hd*.45,vec2(.20,.17))),org*.62*vec3(1.,.9,.8),.5,vec2(0,1));
 // the head turns around its own pivot; ht shifts the face sideways
 vec2 P0=p,pv=vec2(-.40,-.30); p=p-hd-pv; p=vec2(cos(hr)*p.x+sin(hr)*p.y,-sin(hr)*p.x+cos(hr)*p.y)+pv; c=vec2(-.44,-.13);
 r=vec2(.345,.285);
 vec2 q1=p-vec2(-.63,.04); q1=vec2(cos(er.x)*q1.x+sin(er.x)*q1.y,-sin(er.x)*q1.x+cos(er.x)*q1.y)+vec2(-.63,.04);
 vec2 q2=p-vec2(-.25,.04); q2=vec2(cos(er.y)*q2.x+sin(er.y)*q2.y,-sin(er.y)*q2.x+cos(er.y)*q2.y)+vec2(-.25,.04);
 float ear=min(tri(q1,vec2(-.745,-.02),vec2(-.48,.11),vec2(-.705,.345)),tri(q2,vec2(-.40,.11),vec2(-.135,-.02),vec2(-.175,.345)));
 e=min(E(p,c,r),ear-.012);
 lay(sm(.10,.0,e)*(1.-M(e))*.95*A,drk*.08,.2,vec2(0)); n=(p-c)/r; vec2 pf=p-ht;
 st=sm(.25,.6,cos((pf.x-c.x)*38.))*sm(.03,.08,pf.y)*sm(.20,.11,abs(pf.x-c.x));
 st=max(st,sm(.3,.7,sin(p.y*44.))*sm(.24,.31,abs(pf.x-c.x))*step(p.y,-.06)*step(ear,1.)*.7);
 lay(M(e),mix(org*1.14,drk,st*.8)*(vol(p,c,r*1.12)+vec3(1.,.68,.28)*fl*sm(.80,.05,length(P0-fp))),.66,vec2(n.x*.4,1.));
 float ie=min(tri(q1,vec2(-.69,.05),vec2(-.55,.11),vec2(-.685,.255)),tri(q2,vec2(-.33,.11),vec2(-.19,.05),vec2(-.195,.255)));
 lay(M(ie+.004)*.9,vec3(.66,.28,.22)*.85,.4,vec2(0));
 p=pf; vec3 mz=vec3(1.16,.86,.60)*(.58+.42*sm(-.32,-.18,p.y))*(1.+.35*fl);
 lay(M(min(E(p,vec2(-.494,-.248),vec2(.084,.070)),E(p,vec2(-.386,-.248),vec2(.084,.070)))),mz,.60,vec2(0,1));
 lay(M(max(abs(p.x+.44)-.013,abs(p.y+.250)-.030)),drk*.8,.5,vec2(0,1));
 lay(M(E(p,vec2(-.44,-.200),vec2(.044,.030))),vec3(.78,.27,.22),.8,vec2(0));
 for(int k=0;k<2;k++){ float o=k==0?ey.x:ey.y; vec2 w=p-vec2(k==0?-.592:-.288,-.088);
  if(o>.10){ vec2 R_=vec2(.082,.010+.078*o); vec2 v=w-vec2(0,.006); float ed=E(v,vec2(0),R_);
   lay(M(ed-.022),vec3(.050,.020,.012),.8,vec2(1,0)); lay(M(ed),vec3(.74,.60,.17)*(.75+.40*fl),.62,vec2(0,1));
   vec2 pu=lk*vec2(.018,.014); lay(M(max(E(v,pu,vec2(.056,.066)),ed)),vec3(.012,.010,.010),.2,vec2(0));
   lay(M(E(v,pu+vec2(-.020,.026),vec2(.020,.019)))*step(.45,o),vec3(1.35,1.15,.85),.7,vec2(0)); }
  else { float a=abs(length(w*vec2(1.,1.15)-vec2(0.,.030))-.085)-.022;
   lay(M(max(a,w.y-.004)),vec3(.050,.018,.012),.85,vec2(1,0)); } }
 p=P0;
 for(int k=0;k<2;k++){ vec2 pc=vec2(-.60+.20*float(k),-.405)+(k==0?vec2(-pw,-.25*pw):vec2(0));
  lay(sm(.04,.0,E(p,pc,vec2(.11,.062)))*.6,drk*.2,.2,vec2(0));
  lay(M(E(p,pc,vec2(.10+.5*pw,.052))),crm*vec3(1.,.90,.74)*(.55+.4*sm(-.45,-.37,p.y)),.7,vec2(1,0)); } }
void cup(vec2 p){
 lay(.7*sm(.10,-.1,E(p,vec2(.05,-.46),vec2(.86,.34))),vec3(.010,.007,.008),.08,vec2(0)); float w=sm(.9,-.8,p.x);
 lay(M(E(p,vec2(0,-.40),vec2(.74,.30))),vec3(.20,.30,.31)*(.45+1.*w),.5,vec2(1,0));
 lay(M(E(p,vec2(0,-.37),vec2(.60,.22))),vec3(.13,.20,.215)*(.5+w),.35,vec2(1,0));
 float bw=.34+.12*sm(-.45,.12,p.y); float bd=max(abs(p.x)-bw,max(p.y-.10,-.42-p.y+.10*p.x*p.x*0.));
 bd=min(bd,E(p,vec2(0,-.38),vec2(.35,.12))); lay(M(bd),vec3(.40,.58,.56)*(.25+1.05*sm(.45,-.40,p.x)),.62,vec2(.08*sign(p.x),1.));
 lay(M(abs(p.y+.12+.05*(1.-p.x*p.x*5.))-.022)*M(bd),vec3(.07,.15,.22)*(.5+w),.5,vec2(1,0));
 lay(M(E(p,vec2(0,.10),vec2(.465,.175))),vec3(.62,.78,.74)*(.45+.8*w),.72,vec2(1,0));
 lay(M(E(p,vec2(0,.085),vec2(.395,.135))),mix(vec3(.30,.10,.022),vec3(.82,.36,.08),sm(.25,-.35,p.x+p.y))*1.1,.6,vec2(1,0));
 for(int k=0;k<2;k++){ float f=float(k); float y=(p.y-.14)/.80; float x=(f-.5)*.24+.085*sin(y*6.5-6.2831853*(lp*6.)+f*2.)*(.3+y);
  float m=sm(.045,.012,abs(p.x-x))*sm(.0,.18,y)*sm(1.,.35,y);
  lay(m*.34,vec3(.80,.74,.70),.42,vec2(.35*cos(y*6.5-6.2831853*(lp*6.)+f*2.),1.)); } }
void reed(vec2 p){
 for(int i=0;i<9;i++){ float f=float(i),h=h11(f*3.7+b.y*17.); float y=(p.y+1.)/(1.05+.85*h); if(y<0.||y>1.)continue;
  float x=(f-4.)*.085+((f-4.)*.13+.10*(h-.5)+.045*sin(6.2831853*(4.*lp)+f+b.y*5.))*y*y*1.3; float w=.034*(1.-y*.85);
  vec3 c=mix(vec3(.020,.060,.034),mix(vec3(.10,.24,.12),vec3(.22,.26,.09),h),y); c*=mix(vec3(.75,.9,1.2),vec3(1.2,1.,.8),dusk);
  lay(M(abs(p.x-x)-w),c*(.7+.7*h),.55,vec2((f-4.)*.3*y,1.)); } }
void frog(vec2 p){
 lay(.6*sm(.1,-.1,E(p,vec2(0,-.5),vec2(.8,.25))),vec3(.008,.012,.010),.08,vec2(0)); vec3 g=vec3(.22,.50,.13),l=vec3(.66,.74,.36);
 vec3 v=vol(p,vec2(0,-.15),vec2(.72,.6))*1.15;
 lay(M(E(p,vec2(-.50,-.36),vec2(.26,.20))),g*.6*v,.5,vec2(0)); lay(M(E(p,vec2(.50,-.36),vec2(.26,.20))),g*.6*v,.5,vec2(0));
 lay(M(E(p,vec2(0,-.18),vec2(.56,.42+.02*breath))),g*v,.6,vec2(1,.2));
 lay(M(E(p,vec2(0,-.34),vec2(.40,.20+.025*breath))),l*v,.7,vec2(0));
 float bl=step(.04,abs(fract(lp*3.+.35)-.5)); for(int k=0;k<2;k++){ vec2 c=vec2(k==0?-.34:.34,.30);
  lay(M(E(p,c,vec2(.23,.22))),g*1.1*v,.6,vec2(0));
  lay(M(E(p,c+vec2(0,.01),vec2(.115,.115*bl+.02))),vec3(.95,.72,.22)*.9,.8,vec2(0));
  lay(M(E(p,c+vec2(0,.01),vec2(.055,.085*bl+.012))),vec3(.01),.2,vec2(0)); }
 C*=.85; }
void main(){
 int k=int(b.x+.5); if(k==0)cat(q); else if(k==1){ cup(q); C*=.80; } else if(k==2)reed(q); else frog(q); if(A<.02)discard;
 o=vec4(C*A,A); d=vec4(DR*A,DEN*A,A); }
"""

# maple leaves, on the branch (facing the camera) or on the water (flat)
MAPLE_VS = """#version 430
// A: position, size; B: angle, flatness, tone, light
in vec2 g; in vec4 A,B; uniform mat4 VP; uniform vec3 eye; out vec2 q; out vec4 b; flat out vec2 ax; void main(){
 vec3 v=normalize(eye-A.xyz),r=normalize(cross(vec3(0,1,0),v)),u=cross(v,r); r=normalize(mix(r,vec3(1,0,0),B.y));
 u=normalize(mix(u,vec3(0,0,-1),B.y)); float c=cos(B.x),s=sin(B.x); vec2 p=vec2(c*g.x-s*g.y,s*g.x+c*g.y)*A.w;
 q=g; b=B; ax=vec2(-s,c); gl_Position=VP*vec4(A.xyz+r*p.x+u*p.y,1); }
"""

MAPLE_FS = """#version 430
in vec2 q; in vec4 b; flat in vec2 ax; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform float dusk;
""" + COMMON + """
void main(){
 vec2 p=q*1.08+vec2(0.,.12); float th=atan(p.x,p.y),r=length(p),R=.34,v=1.; float L[3]=float[3](1.,.92,.70);
 float T[3]=float[3](0.,.92,1.85);
 for(int i=0;i<3;i++){ float e=abs(abs(th)-T[i]); R=max(R,L[i]*(1.-e/.50)); v=min(v,e*r); } float a=sm(.03,-.03,r-R);
 a=max(a,sm(.05,.03,abs(p.x))*step(p.y,0.)*step(-.95,p.y)); if(a<.03)discard;
 vec3 c=mix(mix(vec3(.62,.13,.05),vec3(1.05,.34,.08),sm(0.,.5,b.z)),vec3(1.30,.72,.20),sm(.5,1.,b.z));
 c*=.55+.45*sm(0.,.8,r)+.5*sm(.05,.0,v); c*=b.w*mix(vec3(.62,.60,.80),vec3(1.1,.95,.85),dusk); o=vec4(c*a,a);
 d=vec4(dir2(ax)*.7*a,.66*a,a); }
"""

# --------------------------------------------------------------- shaders: flower
# the plant sways; whole periods per loop
BEND = """
uniform float ph;
vec3 bend(vec3 p){ float k=pow(max(0.,p.y+5.5)/9.,1.6);
 p.x+=k*(.085*sin(4.*ph+p.x*.5)+.030*sin(9.*ph+p.y*.7+1.)); p.z+=k*.07*cos(5.*ph+p.x*.6); return p; }
"""

# branching veins: each side vein grows out of the main one and ends halfway to the next
VEIN = """
float vline(float x,float n,float w){ return 1.-sm(w*.45,w,abs(fract(x*n+.5)-.5)/n); }
float veins(float s,float v,float n,float seed){
 v+=.035*sin(s*9.+seed)*s+.02*sin(s*21.+seed*2.+v*6.);
 float a=vline(v,n,.034*(1.15-.8*s));
 float r=0.; for(int k=0;k<3;k++){ float s0=.22+.2*float(k); if(s>s0){ float e=pow((s-s0)/(1.-s0),.75)*.5/n;
   float m=.024*(1.05-.65*s);
   float q=v; float i=(fract(q*n+.5)-.5)/n; float jit=.7+.5*h11(floor(q*n+.5)+seed+float(k)*7.);
   r=max(r,(1.-sm(m*.4,m,abs(abs(i)-e*jit*(1.-.28*float(k)))))*(.8-.16*float(k))); } }
 return max(a,r); }
"""

PETAL_VS = """#version 430
// P: angle, length, opening, seed; Q: wetness, width, curl, light
in vec2 g; in vec3 C,N; in vec4 P; in vec4 Q;
in vec2 E; out float dry_; uniform mat4 VP;
""" + BEND + """
out vec3 wp,nn; out vec2 sv; out vec4 q; out float seed; out vec4 clip;
vec3 D,S,U;
vec3 surf(float s,float v){
 float L=P.y, w=Q.y*pow(s,.66)*sqrt(max(0.,1.-pow(s,4.6)));
 float ph=P.z-Q.z*s; float wav=.035*sin(v*4.+P.w*3.)*s*s+.03*sin(v*9.+P.w*7.+s*5.)*s*s*s;
 float a=L*s*cos(ph), u=L*s*sin(ph);
 float notch=.05*exp(-v*v*30.)*s*s*s*s; a-=L*notch;
 return bend(C+D*a+S*(v*w*L*(1.-.10*v*v))+U*(u+L*(.30*v*v*w+wav+.02)));
}
void main(){ U=normalize(N); vec3 T=normalize(cross(U,vec3(.13,.2,1.))),B=cross(U,T);
 D=cos(P.x)*T+sin(P.x)*B; S=cross(U,D);
 float s=max(g.x,.002),v=g.y; vec3 p=surf(s,v); float e=.012;
 float s1=min(s+e,.995),s0=max(s-e,.002);
 nn=normalize(cross(surf(s1,v)-surf(s0,v),surf(s,v+e)-surf(s,v-e))+1e-7);
 wp=p; sv=vec2(s,v); q=Q; seed=P.w; dry_=E.x; gl_Position=VP*vec4(p,1); clip=gl_Position; }
"""

PETAL_FS = """#version 430
in vec3 wp,nn; in vec2 sv; in vec4 q; in float seed; in float dry_; in vec4 clip;
layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform vec3 eye; uniform sampler2D back; uniform float beat;
""" + COMMON + VEIN + """
void main(){
 float s=sv.x,v=sv.y; vec3 N=normalize(nn),V=normalize(eye-wp); float side=sign(dot(N,V)); N*=side; float nv=abs(dot(N,V));
 vec3 Lm=normalize(vec3(-.55,.95,.45)),Lb=normalize(vec3(.7,.35,-.8)); vec3 Hh=normalize(Lm+V);
 float ve=veins(s,v*.92,3.5,seed);
 // wet front: from the tip to the base, a little faster along the veins
 float fr=.62*(1.-s)+.20*abs(v)+.32*(fbm(sv*vec2(5.,3.)+seed)-.5)-.07*ve;
 float wet=sm(-.06,.06,q.x*1.15-.08-fr);
 float back_=sm(-.07,.07,dry_*1.15-.08-fr); wet*=1.-back_;
 float line=exp(-pow((q.x*1.15-.08-fr)/.035,2.))*step(.02,q.x)*step(q.x,.98)+.5*exp(-pow((dry_*1.15-.08-fr)/.03,2.))*step(.02,
    dry_)*step(dry_,.98);
 // dry: translucent bone white
 float dif=.5+.5*dot(N,Lm); float tr=pow(max(0.,.5-.5*dot(N,Lb)),1.5);
 vec3 dry=mix(vec3(.80,.86,.55),vec3(1.55,1.46,1.28),sm(.02,.30,s));
 float occ=mix(.34,1.,sm(.0,.42,s));
 dry*=(.07+.95*dif*dif)*occ; dry+=vec3(.20,.22,.17)*tr*.5; dry*=1.-.20*ve; dry*=.93+.12*fbm(sv*vec2(3.,26.)+seed);
 dry*=mix(vec3(.60,.72,.88),vec3(1.06,1.,.91),dif);
 // glass: rim light, veins, refraction, reflection
 float fres=pow(1.-nv,2.6), rim=sm(.80,1.,abs(v))*.8+sm(.90,1.,s);
 vec2 suv=clip.xy/clip.w*.5+.5; vec3 rf=texture(back,suv+N.xy*.045).rgb;
 float sp=pow(max(dot(N,Hh),0.),90.)*1.6+pow(max(dot(N,Hh),0.),14.)*.04;
 vec2 bc=sv*vec2(9.,5.); vec2 bi=floor(bc); vec2 bo=h22(bi+seed*13.); vec2 bd=(fract(bc)-.25-.5*bo)*vec2(1.,1.15);
 float br=.07+.12*h21(bi+seed);
 float on=step(.60,h21(bi*1.7+seed))*step(.18,s); float bl=length(bd);
 float bead=on*((1.-sm(br*.75,br,bl))*sm(br*.3,br*.9,bl)*.55+1.8*(1.-sm(.02,.055,length(bd-vec2(.35,-.3)*br))));
 vec3 ice=mix(vec3(.16,.62,1.),vec3(.50,.90,1.),ve);
 float run=.55+.45*beat+beat*1.2*exp(-pow((s-.55)/.18,2.));
 vec3 gl=ice*ve*(.50+.55*s)*run+vec3(.42,.78,.95)*(fres*.60+rim*.42)+vec3(.80,.95,1.)*(sp*.6+bead)+rf*.80;
 gl+=vec3(1.,.72,.30)*exp(-s*9.)*.35;
 float ga=clamp(.13+.45*fres+.55*ve+.45*rim+sp+bead*.8,0.,.95);
 vec3 c=mix(dry*.98,gl,wet); float a=mix(.985,ga,wet); c+=vec3(.65,.95,1.)*line*.8; a=max(a,line*.8);
 c*=q.w;
 // characters follow the veins; on glass only veins and rims are written
 float vx=dFdx(v),vy=dFdy(v); vec2 al=vec2(vy,-vx); if(abs(v)>.82) al=vec2(dFdy(v),-dFdx(v));
 float den=mix(.62+.25*dif-.22*ve,.10+.75*ve+.6*rim+.5*fres+bead,wet);
 float st=mix(.85,clamp(ve+rim+fres,0.,1.),wet);
 o=vec4(mix(c*a,c*max(a,.0),1.),a); if(wet>.5) o.rgb=c*mix(1.,a,.35);
 d=vec4(dir2(al)*st*a,clamp(den,0.,1.)*a,a);
}
"""

LEAF_VS = """#version 430
in vec2 g; in vec3 C,N; in vec4 P; uniform mat4 VP;
""" + BEND + """
// P: angle, radius, light, seed
out vec3 wp,nn; out vec2 pt; out vec4 pp;
""" + COMMON + """
vec3 T,B,U;
// 0 tip, 1 stem: deeply lobed, toothed
float rad(float th){ float a=abs(th)/3.14159;
 float lobe=.80+.20*pow(abs(cos(th*3.5)),.55); float tooth=.035*(1.-2.*abs(fract(th*9.55)-.5));
 return (lobe+tooth)*mix(1.,.25,sm(.90,1.,a)); }
vec3 surf(float r,float th){ float R=rad(th)*P.y*r; float dr=-.26*r*r*P.y-.05*P.y*r*cos(th*7.)-.02*P.y*sin(th*13.+P.w)*r*r;
 return bend(C+(T*cos(th)+B*sin(th))*R+U*dr); }
void main(){ U=normalize(N); vec3 a=normalize(cross(U,vec3(.1,.0,1.))),b=cross(U,a); T=cos(P.x)*a+sin(P.x)*b; B=cross(U,T);
 float r=max(g.x,.01),th=g.y*3.14159; float e=.01; vec3 p=surf(r,th);
 nn=normalize(cross(surf(r+e,th)-surf(r-e,th),surf(r,th+e)-surf(r,th-e))+1e-7); wp=p; pt=vec2(r,th); pp=P;
 gl_Position=VP*vec4(p,1); }
"""

LEAF_FS = """#version 430
in vec3 wp,nn; in vec2 pt; in vec4 pp; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform vec3 eye;
uniform float rain,beat;
""" + COMMON + VEIN + """
void main(){ float r=pt.x,th=pt.y; vec3 N=normalize(nn),V=normalize(eye-wp); N*=sign(dot(N,V));
 vec3 Lm=normalize(vec3(-.55,.95,.45)),Hh=normalize(Lm+V);
 float k=th/3.14159*3.5; float qk=abs(fract(k+.5)-.5)*2.; float ch=(r-qk*.30)*8.;
 float ve=max(vline(k/3.5,3.5,.016*(1.3-r)),(1.-sm(.03,.10,abs(fract(ch)-.5)))*sm(.12,.25,r)*(1.-.5*qk)*.6);
 float main_=vline(k/3.5,3.5,.02*(1.2-r));
 float rib=.5+.5*sin((abs(fract(k+.5)-.5)*2.2-r)*46.);
 float dif=max(0.,.5+.5*dot(N,Lm)); vec3 c=mix(vec3(.010,.050,.034),vec3(.085,.23,.10),dif*dif);
 c*=.86+.10*rib*sm(.1,.4,r); c+=vec3(.07,.15,.08)*ve*(.3+dif);
 float sp=pow(max(dot(N,Hh),0.),mix(12.,46.,rain));
 c+=mix(vec3(.04,.07,.06),vec3(.30,.52,.60),rain)*sp*(.35+.8*fbm(wp.xy*5.+3.));
 c+=vec3(.05,.11,.13)*pow(1.-abs(dot(N,V)),3.);
 vec2 bi=floor(vec2(r*9.,k*4.)); vec2 bf=fract(vec2(r*9.,k*4.))-.5;
 float bead=step(.80,h21(bi+pp.w))*(1.-sm(.10,.2,length(bf)))*rain; c+=vec3(.5,.8,.9)*bead*.6;
 c*=pp.z*pp.z*(.20+.62*exp(-dot(wp.xy-vec2(-.2,-1.2),wp.xy-vec2(-.2,-1.2))*.10)); float tx=dFdx(th),ty=dFdy(th);
 vec2 al=vec2(ty,-tx); float q=sign(fract(k+.5)-.5); vec2 ac=vec2(dFdy(r),-dFdx(r));
 vec2 dr=normalize(al+1e-7)+ (main_>.3?vec2(0):normalize(ac+1e-7)*q*.75);
 float den=(.24+.26*dif+.25*ve+bead)*mix(.55,1.,pp.z);
 o=vec4(c,1); d=vec4(dir2(dr)*.8,clamp(den,0.,1.),1); }
"""

# stems and twigs
_TUBE = """#version 430
in vec2 g; in vec3 A,M,B; in vec4 K; in vec2 R; uniform mat4 VP; uniform vec3 eye; out vec3 nn; out vec4 k; out vec3 wp;
out float u;
""", """
vec3 bz(float t){ return bend(mix(mix(A,M,t),mix(M,B,t),t)); }
void main(){ vec3 p=bz(g.x),t=normalize(bz(g.x+.01)-bz(g.x-.01)),v=normalize(eye-p),s=normalize(cross(t,v));
 float r=mix(R.x,R.y,g.x); if(K.w>1.5) r=R.x*sqrt(max(0.,1.-pow(2.*g.x-1.,2.)));
 nn=normalize(s*g.y+v*sqrt(max(0.,1.-g.y*g.y))); wp=p+s*g.y*r; k=K; u=g.x; gl_Position=VP*vec4(wp,1); }
"""
TUBE_VS = _TUBE[0] + BEND + _TUBE[1]
TWIG_VS = _TUBE[0] + "vec3 bend(vec3 p){ return p; }" + _TUBE[1]

TUBE_FS = """#version 430
in vec3 nn,wp; in vec4 k; in float u; layout(location=0) out vec4 o; layout(location=1) out vec4 d; uniform vec3 eye;
uniform float beat;
""" + COMMON + """
void main(){ vec3 N=normalize(nn),L=normalize(vec3(-.55,.95,.45)); float f=.5+.5*dot(N,L); vec3 c=k.rgb*(.12+.95*f*f);
 c+=k.rgb*pow(max(dot(N,normalize(L+normalize(eye-wp))),0.),30.)*.6; if(k.w>1.5) c*=1.25+.7*beat;
 vec2 t=vec2(dFdy(u),-dFdx(u)); t=vec2(-t.y,t.x); o=vec4(c,1); d=vec4(dir2(t)*.9,.45+.45*f,1); }
"""

# drops and fireflies
DROP_VS = """#version 430
in vec2 g; in vec4 A; in vec2 B; uniform mat4 VP; uniform vec3 eye; out vec2 q; out float br;
void main(){ vec3 v=normalize(eye-A.xyz),s=normalize(cross(vec3(0,1,0),v)),u=cross(v,s); q=g; br=B.y;
 gl_Position=VP*vec4(A.xyz+s*g.x*A.w+u*g.y*A.w*B.x,1); }
"""

DROP_FS = """#version 430
in vec2 q; in float br; layout(location=0) out vec4 o; layout(location=1) out vec4 d;
void main(){
 float r=length(q); if(r>1.) discard; float e=smoothstep(1.,.75,r);
 float l=.35+.65*smoothstep(.3,.95,r)+1.6*exp(-dot(q-vec2(-.3,.4),q-vec2(-.3,.4))*14.);
 float a=e*min(1.,br); o=vec4(vec3(.62,.90,1.)*l*a*(.6+.6*br),a*.75); d=vec4(0,0,.95*a,a); }
"""
FIREFLY_FS = DROP_FS.replace("vec3(.62,.90,1.)", "vec3(1.5,1.05,.35)")


# --------------------------------------------------------------- character engine
def glyph_atlas(cell):
    """three rows of characters: thin strokes, bold strokes, density ramp"""
    pygame.font.init()
    big, rows = 160, []
    for chars, bold in (("-/|\\  ", False), ("-/|\\  ", True), (" .:+*#", True)):
        font, line = pygame.font.SysFont("consolas", big, bold=bold), []
        for ch in chars:
            tile = np.zeros((big, big), np.float32)
            if ch != " ":
                a = pygame.surfarray.array_alpha(font.render(ch, True, (255, 255, 255))).T / 255.0
                ys, xs = np.nonzero(a > 0.2)
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                fill = .74 if ch in "-|+*#" else .86
                k = 1.15 if ch in ".:" else big * fill / max(a.shape)
                if ch == "#":
                    k *= 1.12
                s = pygame.surfarray.make_surface((a.T[..., None] * 255).repeat(3, 2).astype(np.uint8))
                s = pygame.transform.smoothscale(s, (max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))))
                g = pygame.surfarray.array3d(s)[..., 0].T / 255.0
                g = g[:big, :big]
                y0, x0 = (big - g.shape[0]) // 2, (big - g.shape[1]) // 2
                tile[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
            k = big // cell
            line.append(tile[:k * cell, :k * cell].reshape(cell, k, cell, k).mean((1, 3)))
        rows.append(np.concatenate(line, 1))
    return np.concatenate(rows, 0).astype(np.float32)


def put(p, **kw):
    """set the uniforms that this program actually has"""
    for k, v in kw.items():
        if k in p:
            p[k].value = v


class Stage:
    """Render targets, and the pass that turns the picture into characters."""

    def __init__(self):
        self.ctx = c = moderngl.create_standalone_context(require=430)
        c.gc_mode = "auto"
        self.msfbo = c.framebuffer([c.texture((W, H), 4, samples=4, dtype="f2") for _ in range(2)],
                                   c.depth_texture((W, H), samples=4))
        self.tex = [c.texture((W, H), 4, dtype="f2") for _ in range(2)]
        self.fbo = c.framebuffer(self.tex)
        self.back = c.texture((W, H), 4, dtype="f2")
        self.backfbo = c.framebuffer([self.back, c.texture((W, H), 4, dtype="f2")])
        self.b = [c.texture((W // 6, H // 6), 4, dtype="f2") for _ in range(2)]
        self.bf = [c.framebuffer([t]) for t in self.b]
        self.out = c.framebuffer([c.texture((W, H), 3)])
        for t in self.tex + self.b + [self.back]:
            t.repeat_x = t.repeat_y = False
        a = glyph_atlas(CELL)
        self.atlas = c.texture((a.shape[1], a.shape[0]), 1, a.tobytes(), dtype="f4")
        self.atlas.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.blur, self.final = self.quad(BLUR_FS), self.quad(FINAL_FS)

    def quad(self, fs):
        p = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=fs)
        return p, self.ctx.vertex_array(p, [])

    def begin(self):
        self.msfbo.use()
        self.ctx.clear(0, 0, 0, 1)

    def grab_back(self):
        """copy the opaque scene, the glass petals refract it"""
        self.ctx.copy_framebuffer(self.backfbo, self.msfbo)
        self.msfbo.use()

    def finish(self, bg=.30, gain=2.5, bloom=.30, expo=1.75, th=.62, hi=.14):
        c = self.ctx
        c.copy_framebuffer(self.fbo, self.msfbo)
        c.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        p, va = self.blur
        src = self.tex[0]
        for i, (d, t) in enumerate((((6 / W, 0), th), ((0, 6 / H), 0.), ((14 / W, 0), 0.), ((0, 14 / H), 0.))):
            self.bf[i % 2].use()
            src.use(0)
            put(p, src=0, d=d, th=t)
            va.render(moderngl.TRIANGLES, 3)
            src = self.b[i % 2]
        self.out.use()
        p, va = self.final
        for i, t in enumerate((self.tex[0], self.tex[1], self.b[1], self.atlas)):
            t.use(i)
        put(p, col=0, ori=1, blm=2, atlas=3, R=(W, H), C=float(CELL), BG=bg, GAIN=gain, BLOOM=bloom, EXPO=expo, HI=hi)
        va.render(moderngl.TRIANGLES, 3)
        return np.frombuffer(self.out.read(components=3, alignment=1), np.uint8).reshape(H, W, 3)[::-1].copy()


# --------------------------------------------------------------- koi
NU, NF = 46, 22                         # body resolution: along, around
_U = [0, .015, .05, .12, .25, .40, .60, .80, .92, 1]
WIDE = [.004, .030, .058, .088, .112, .108, .076, .040, .024, .016]
TALL = [.004, .026, .050, .080, .112, .116, .088, .054, .040, .044]


def curve(pts, n):
    """Catmull-Rom path, resampled at equal steps"""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        t = np.linspace(0, 1, 160, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    q = np.vstack(out)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    g = np.linspace(0, s[-1], n)
    return np.stack([np.interp(g, s, q[:, k]) for k in range(3)], 1)


def strip(nu, nv):
    """triangle indices of a nu x nv grid"""
    i = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    return np.stack([a, b, c, a, c, d], -1).ravel()


def glide(t, lazy):
    """a long glide, then one lazy kick"""
    return t + lazy * np.sin(4 * np.pi * t)


class Koi:
    """Swims one lap of a closed path per loop. Body and fins are rebuilt from the spine every frame."""

    def __init__(self, coat, size, pts, depth, beats, start, way=1, lazy=.02, rise=None):
        p = np.array([(x, depth, z) for x, z in pts], float)[::way]
        q = curve(np.vstack([p[-3:], p, p[:3]]), 3000)
        d = np.linalg.norm(q - p[0], axis=1)
        i, j = int(np.argmin(d[:1500])), 1500 + int(np.argmin(d[1500:]))
        self.path = q[i:j + 1].copy()
        self.path[-1] = self.path[0]
        self.far = np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum()
        self.coat, self.size, self.beats, self.start, self.lazy = coat, size, beats, start, lazy
        self.peak = rise or 0.                                    # the beat it comes up to the surface
        self.lift = -.12 - depth if rise is not None else 0.

    def spine(self, b, u):
        """points along the spine, u = 0 nose, 1 root of the tail"""
        t = b / LOOP + self.start
        d = (glide(t, self.lazy) - u * self.size / self.far) % 1
        g = np.linspace(0, 1, len(self.path))
        c = np.stack([np.interp(d, g, x) for x in self.path.T], -1)
        a = (b - self.peak + 12) % 24 - 12
        c[:, 1] += self.lift * np.clip(1 - 1.1 * u, 0, 1) * np.exp(-(a / .9) ** 2)
        fwd = unit(-np.gradient(c, axis=0))
        side = unit(np.cross(fwd, (0., 1., 0.)))
        speed = 1 + self.lazy * np.cos(4 * np.pi * t) * 4 * np.pi
        sway = self.size * (.008 + .075 * u ** 2) * (.70 + .30 * speed ** 2)
        return c + side * (sway * np.sin(2 * np.pi * (b / self.beats - u)))[:, None]

    def mesh(self, b):
        """returns (body, fins); a vertex is position, normal, direction, uv, kind, coat"""
        L = self.size
        u = np.linspace(0, 1.45, 88)
        c = self.spine(b, u)
        T = unit(-np.gradient(c, axis=0))
        S = unit(np.cross(T, (0., .45, .9)))
        U = np.cross(S, T)

        def at(a, x):
            return np.stack([np.interp(x, u, a[:, k]) for k in range(3)], -1)
        ub = np.linspace(0, 1, NU) ** 1.15
        f = np.linspace(0, 2 * np.pi, NF)
        cb, tb, sb, vb = (at(x, ub)[:, None] for x in (c, T, S, U))
        w, h = (np.interp(ub, _U, x)[:, None, None] * L for x in (WIDE, TALL))
        cf, sf = np.cos(f)[None, :, None], np.sin(f)[None, :, None]
        p = cb + sb * w * cf + vb * h * sf
        n = unit(sb * cf / (w + 1e-4) + vb * sf / (h + 1e-4))
        body = self._pack(p, n, np.broadcast_to(tb, p.shape), np.broadcast_to(ub[:, None], (NU, NF)),
                          np.broadcast_to(f[None], (NU, NF)), 0.)
        fins = []
        ph = 2 * np.pi * b / self.beats
        r = np.linspace(0, 1, 16)
        # tail: continues the spine
        a = np.linspace(-1, 1, 19)
        ln = .23 + .17 * np.abs(a) ** 1.4
        q = 1 + r[:, None] * ln[None]
        cq, sq, uq = at(c, q), at(S, q), at(U, q)
        op = (.045 + .62 * r[:, None] * ln[None]) * a[None]
        fins.append(self._fin(cq + (uq * .62 + sq * .78) * op[..., None] * L, r, a * .5 + .5, 1.))
        # pectoral and pelvic fins
        a = np.linspace(0, 1, 13)
        for x, ln, spread, beat in ((.22, .24, .95, 1.), (.56, .13, .7, .5)):
            for e in (-1, 1):
                flap = .22 * np.sin(ph * .5 + (0 if e > 0 else .7)) * beat
                th = .42 + spread * a + flap
                rl = ln * (1 - .42 * a ** 1.5)
                c0, t0, s0, u0 = (at(v, np.array([x]))[0] for v in (c, T, S, U))
                root = c0 + s0 * e * np.interp(x, _U, WIDE) * L * .82 - u0 * .02 * L
                way = s0[None] * e * np.cos(th)[:, None] - t0[None] * np.sin(th)[:, None]
                p = root + (r[:, None, None] ** .9) * rl[None, :, None] * L * way[None] \
                    - t0 * .05 * L * a[None, :, None] * (1 - r[:, None, None]) \
                    + u0 * (.05 * L * np.sin(r * 2.6 + flap * 3) * r)[:, None, None]
                fins.append(self._fin(p, r, a, .9))
        # dorsal fin
        a = np.linspace(0, 1, 15)
        x = .34 + .30 * a
        hh = .085 * np.sin(np.pi * np.clip(a * .88 + .12, 0, 1)) ** .6
        q = x[None] + r[:, None] * .07
        p = at(c, q) + at(U, q) * ((np.interp(x, _U, TALL) * .9)[None] + r[:, None] * hh[None])[..., None] * L \
            + at(S, q) * (.035 * L * r[:, None] * np.sin(ph + a * 3)[None])[..., None]
        fins.append(self._fin(p, r, a, .8))
        return body, fins

    def _fin(self, p, r, a, kind):
        gr, ga = np.gradient(p, axis=0), np.gradient(p, axis=1)
        R, A = np.meshgrid(r, a, indexing="ij")
        return self._pack(p, unit(np.cross(gr, ga)), unit(gr), R, A, kind), p.shape[:2]

    def _pack(self, p, n, d, u, v, kind):
        k = np.broadcast_to(np.array((kind, self.coat), float), p.shape[:2] + (2,))
        return np.concatenate([p, n, d, u[..., None], v[..., None], k], -1).reshape(-1, 13).astype("f4")


# --------------------------------------------------------------- flower
class Flower:
    """Instance tables of the plant, in its own space. The scene shrinks it and puts it on the bank."""
    # center, facing, length, opening, roll
    HEADS = [((-.35, 1.55, .9), (-.10, .42, 1.), 1.42, .34, .2), ((1.62, 2.35, -.1), (.50, .55, .8), 1.12, .42, .9),
             ((-1.95, 2.75, -.5), (-.55, .62, .65), 1.06, .46, .5), ((1.55, .42, .35), (.55, .10, .95), 1.02, .40, 1.3),
             ((.15, 3.55, -.9), (.05, .85, .55), .98, .52, .1), ((-2.15, .55, -.1), (-.75, .18, .75), .94, .50, .7)]
    BUDS = [((-.95, 4.35, -1.0), (-.2, 1., .2), .50), ((1.25, 3.95, -1.2), (.35, 1., .1), .46),
            ((2.55, 1.45, -.6), (.9, .55, .2), .44)]
    # center, facing, radius, light, angle
    LEAVES = [((-2.0, -2.35, .2), (-.16, .80, .62), 2.15, .86, 2.4), ((2.15, -2.75, .0), (.22, .84, .55), 2.05, .74, .8),
              ((.1, -4.3, .9), (.05, .80, .62), 2.1, .60, 1.6)]

    def __init__(self, eye):
        self.leaves = np.array([(*p, *unit(n), a, r, li, i * 1.7) for i, (p, n, r, li, a) in enumerate(self.LEAVES)], "f4")
        self.tubes = self._tubes()
        self.petals = self._petals(eye)
        self._schedule()

    def _tubes(self):
        out, rng = [], np.random.default_rng(4)
        green, gold = (.13, .25, .11), (1., .62, .16)
        node = np.array((-.1, -.35, -.5))

        def add(a, m, b, col, kind, r0, r1):
            out.append((*a, *m, *b, *col, kind, r0, r1))
        add((.1, -5.6, -.2), (.25, -2.6, -.6), node, green, 1., .13, .09)
        for p, n, *_ in self.HEADS + self.BUDS:
            p, n = np.array(p), unit(n)
            add(node, (node + p) / 2 + np.array((.0, .35, -.45)), p - n * .04, green, 1., .065, .042)
        for p, n, L, *_ in self.HEADS:      # pistil and six stamens
            p, n = np.array(p), unit(n)
            a = unit(np.cross(n, (.13, .2, 1.)))
            b = np.cross(n, a)
            add(p - n * .02, p + n * .1 * L, p + n * .27 * L, (.34, .50, .16), 2., .105 * L, 0)
            for i in range(6):
                th = i * np.pi / 3 + .52 + rng.normal(0, .07)
                d = a * np.cos(th) + b * np.sin(th)
                e = p + n * (.27 + rng.normal(0, .015)) * L + d * .23 * L
                add(p, p + n * .16 * L + d * .06 * L, e, (.75, .74, .42), 1., .020 * L, .014 * L)
                ax = unit(n + d * .5)
                add(e - ax * .075 * L, e, e + ax * .085 * L, gold, 2., .040 * L, 0)
        return np.array(out, "f4")

    def _petals(self, eye):
        """per petal: center, normal, angle, length, opening, seed, wetness, width, curl, light; far to near"""
        out = []
        for i, (p, n, L, opening, roll) in enumerate(self.HEADS):
            rng = np.random.default_rng(i + 20)
            for k in range(6):
                inner = k % 2
                out.append((*(np.array(p) + unit(n) * .03 * inner), *unit(n), roll + k * np.pi / 3 + rng.normal(0, .06),
                            L * rng.uniform(.93, 1.05), opening + .10 * inner + rng.normal(0, .06), i * 7 + k,
                            0., rng.uniform(.43, .49), .42 + rng.normal(0, .12), 1. if p[2] > -.3 else .82))
        for i, (p, n, L) in enumerate(self.BUDS):
            for k in range(5):
                out.append((*p, *unit(n), k * 1.257, L, 1.42, 90 + i * 7 + k, 0., .52, -.22, .72))
        a = np.array(out, "f4")
        mid = a[:, :3] + a[:, 3:6] * .2
        ax = np.cross(a[:, 3:6], (.13, .2, 1.))
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        ay = np.cross(a[:, 3:6], ax)
        mid += (ax * np.cos(a[:, 6:7]) + ay * np.sin(a[:, 6:7])) * a[:, 7:8] * .5
        return a[np.argsort(-np.linalg.norm(mid - eye, axis=1))]

    def _schedule(self):
        """the beat every petal gets its drop, and the beat it starts to dry"""
        a = self.petals
        rng = np.random.default_rng(8)
        head = np.where(a[:, 9] >= 90, 6, a[:, 9] // 7).astype(int)
        k = (a[:, 9] % 7).astype(int)
        order = np.array([0., 2.2, 3.2, 1.7, 4.0, 2.8, 4.6])
        hit = order[head] + np.where(head == 0, k * .62, rng.uniform(0, 1.7, len(a)))
        # the first drop lands on the petal of the main flower whose tip is highest
        U, ang, L = a[:, 3:6], a[:, 6:7], a[:, 7]
        T = np.cross(U, (.13, .2, 1.))
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        D = np.cos(ang) * T + np.sin(ang) * np.cross(U, T)
        s = .86
        ph = a[:, 8] - a[:, 12] * s
        tip = a[:, :3] + D * (L * s * np.cos(ph))[:, None] + U * (L * s * np.sin(ph) + .05)[:, None]
        main = np.nonzero(head == 0)[0]
        top, first = main[np.argmax(tip[main, 1])], main[np.argmin(hit[main])]
        hit[[top, first]] = hit[[first, top]]
        hit[top] = 0.
        self.hit = hit + 4.5
        self.dry = 16.6 + rng.uniform(0, 2.2, len(a)) + .36 * head + .6

    def state(self, b):
        """petal table at beat b, plus how far each petal has dried"""
        a = self.petals.copy()
        a[:, 10], dry = wetness(b, self.hit, self.dry)
        a[:, 8] += ring(b, self.hit) + ring(b + LOOP, self.hit)
        a[:, 13] *= 1 + .9 * a[:, 10] * (1 - dry) + .5 * pulse(b)
        return np.concatenate([a, dry[:, None], a[:, :1] * 0], 1).astype("f4")


def grid(nu, nv):
    """triangle list, u in 0..1 and v in -1..1"""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing="ij")
    p = np.stack([u, v], -1).astype("f4")
    a, b, c, e = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    return np.stack([a, b, c, a, c, e], 2).reshape(-1, 2)


# --------------------------------------------------------------- scene
class Scene:
    # stops of the floating maple leaves; each leaf moves one stop further every loop
    WAY = np.array([(1.2, -3.6), (.1, -2.5), (-1.2, -2.9), (-2.5, -1.7), (-2.1, -.2), (-2.9, 1.2), (-1.9, 2.3), (-1.5, 3.9)])
    # path of the firefly next to the cat, in cat space
    BUG = [(12.6, (-2.55, 1.75)), (14.2, (-1.06, .20)), (15.2, (-.95, .24)), (16.6, (-.95, .31)), (19.2, (-.97, .30))]
    # paper lanterns: center x, z, drift x, z, phase
    BOATS = ((-2.75, -3.6, .35, .30, 0.), (.55, -4.9, .40, .22, 2.), (-3.15, .55, .25, .42, 4.1))

    def __init__(self):
        self.st = st = Stage()
        self.ctx = c = st.ctx
        self.gpu = c.info["GL_RENDERER"]
        self.vp = look_at(EYE, AT, WIDTH)
        M = np.array(self.vp).reshape(4, 4).T
        self.ivp = tuple(np.linalg.inv(M).T.astype("f4").ravel())
        # the flower lives in its own space, the matrix that places it goes into its VP
        cs, sn = np.cos(TILT), np.sin(TILT)
        R = np.array([[1, 0, 0], [0, cs, sn], [0, -sn, cs]])
        A = np.eye(4)
        A[:3, :3] = SCALE * R
        A[:3, 3] = PLANT - SCALE * R @ np.array((.1, -5.4, -.2))
        self.vpf = tuple((M @ A).T.astype("f4").ravel())
        self.eyef = (np.linalg.inv(A) @ np.r_[EYE, 1])[:3]
        self.flower = Flower(self.eyef)

        def mk(vs, fs):
            return c.program(vertex_shader=vs, fragment_shader=fs)
        self.bed, self.garden, self.rain = st.quad(BED_FS), st.quad(SCENE_FS), st.quad(RAIN_FS)
        self.p_koi, self.p_paint, self.p_maple = mk(KOI_VS, KOI_FS), mk(PAINT_VS, PAINT_FS), mk(MAPLE_VS, MAPLE_FS)
        self.p_petal, self.p_leaf = mk(PETAL_VS, PETAL_FS), mk(LEAF_VS, LEAF_FS)
        self.p_stem, self.p_twig = mk(TUBE_VS, TUBE_FS), mk(TWIG_VS, TUBE_FS)
        self.p_fly, self.p_drop = mk(DROP_VS, FIREFLY_FS), mk(DROP_VS, DROP_FS)
        self.g_petal, self.g_leaf, self.g_tube = (c.buffer(grid(*a).tobytes()) for a in ((54, 30), (44, 190), (22, 9)))
        self.g_quad = c.buffer(np.array([(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)], "f4").tobytes())
        self.koi_index = c.buffer(strip(NU, NF).astype("i4").tobytes())
        # everything below the surface is drawn here first
        self.uw = [c.texture((W, H), 4, dtype="f2") for _ in range(2)]
        for t in self.uw:
            t.repeat_x = t.repeat_y = False
        self.uwf = c.framebuffer(self.uw, c.depth_texture((W, H)))

        # coat (0 red and white, 1 gold, 2 white with a red spot, 3 blue and orange, 4 orange),
        # size, path, depth, beats per tail stroke, start
        self.koi = [
            Koi(0, 2.55, [(-2.57, 1.81), (-.03, 2.24), (1.3, 1.27), (1.52, -.98), (.23, -2.19), (-2.51, -1.73), (-3.46, -.03)],
                -.34, 1.5, .40, rise=8.4),
            Koi(1, 2.25, [(1.13, -4.92), (-.61, -5.54), (-2.48, -4.25), (-3.16, -1.89), (-1.8, -.23), (.77, .1), (2.13, -1.63)],
                -.62, 4 / 3, .77, -1),
            Koi(2, 1.85, [(1.1, -.4), (2.24, 1.23), (1.37, 2.0), (-1.97, 1.88), (-2.72, .33), (-2.07, -.93), (-.4, -1.34)],
                -.50, 1.2, .34, -1, rise=12.6),
            Koi(4, 1.35, [(.18, -3.36), (1.4, -2.), (.72, .32), (-1.2, .9), (-2.72, -1.21), (-2.13, -3.33)],
                -.28, 1., .455, rise=22.2),
            Koi(3, 2.0, [(-3.18, .94), (-.01, 1.57), (2.02, .03), (1.72, -2.93), (-.76, -4.01), (-3.75, -1.65)],
                -.86, 1.5, .645)]

        r = np.random.default_rng(9)
        n = 62
        t = r.random(n) ** .8
        self.branch = np.stack([5.7 - 2.6 * t + r.normal(0, .30, n), 4.4 - 1.5 * t + r.normal(0, .30, n),
                                -6.6 + 1.3 * t + r.normal(0, .3, n), r.uniform(.17, .30, n), r.uniform(-1, 1, n) + 3.1,
                                np.zeros(n), r.random(n), r.uniform(.35, .85, n)], 1)
        twig = [((6.6, 4.6, -7.), (4.6, 4.3, -6.2), (3.2, 2.9, -5.3), .085, .022),
                ((5.7, 4.2, -6.4), (4.9, 3.5, -5.9), (4.7, 2.7, -5.5), .04, .014),
                ((5.4, 4.2, -6.4), (4.6, 4.2, -6.3), (4.0, 3.8, -6.2), .035, .012)]
        self.twig = np.array([(*a, *m, *b, .085, .048, .038, 1., r0, r1) for a, m, b, r0, r1 in twig], "f4")

        r = np.random.default_rng(5)
        r.random(105), r.normal(size=315), r.random(420)    # skip ahead, so the fireflies match the video
        self.fire = r.random((26, 6))
        shore = [(-4.6, -4.35), (-3.75, -5.75), (-2.45, -6.25), (-.35, -6.35), (1.35, -6.25), (3.85, -5.9), (4.75, -4.5),
                 (-4.75, -2.6), (-4.75, .5), (4.8, -1.9), (4.75, .6), (-4.6, 2.2)]
        self.up = np.cross(unit(EYE - AT), (1, 0, 0))
        self.cat = self.at(742, 1512, 1.10), 1.08 * 1.27
        # position, size; kind, seed, side
        self.paint = np.array([(x, .62, z, r.uniform(.55, .85), 2., r.random(), 1., 0.) for x, z in shore]
                              + [(*self.at(918, 952, .40), .50, 3., 0., 1., 0.), (*self.at(705, 1765, .62), .52, 1., 0., 1., 0.),
                                 (*self.cat[0], self.cat[1], 0., 0., 1., 0.)], "f4")
        self.frog = self.paint[-3][1]

    # ---- places
    def at(self, px, py, y):
        """world point at height y that shows up at pixel (px, py)"""
        M = np.array(self.ivp).reshape(4, 4).T
        a = M @ np.array((px / W * 2 - 1, 1 - py / H * 2, 1., 1.))
        d = a[:3] / a[3] - EYE
        return EYE + d * (y - EYE[1]) / d[1]

    def on_cat(self, x, y, near=.5):
        p, s = self.cat
        return p + np.array((1., 0, 0)) * x * s + self.up * y * s + unit(EYE - p) * near

    def kiss(self):
        """the point on the water above the smallest koi at beat 22.2"""
        c = self.koi[3].spine(22.2, np.linspace(0, 1, 9))[0]
        return np.array((c[0], .05, c[2]))

    # ---- things that move
    def visitor(self, b):
        """The firefly: comes over the pond, trades blinks with the cat, lands on the water."""
        x, y = (keys(b, *[(t, p[k]) for t, p in self.BUG]) for k in (0, 1))
        w = self.on_cat(x + .035 * np.sin(b * 3.1), y + .03 * np.sin(b * 4.3 + 1))
        k = float(ease(19.2, 22.1, b))
        w = w * (1 - k) + self.kiss() * k
        w[1] += .54 * np.sin(np.pi * k)
        glow = keys(b, (12.4, 0), (13.2, .8), (17.9, .85), (18.5, .12), (18.9, .12), (19.5, 1.), (21.9, .95), (22.5, 0))
        return w, (x, y), glow, glow * (1 - k)

    def boats(self, b):
        """floating lanterns: x, z, angle, height"""
        t = 2 * np.pi * b / LOOP
        return np.array([(x + rx * np.cos(t + ph), z + rz * np.sin(t + ph), .4 + i + .35 * np.sin(t + ph),
                          .02 + .018 * np.sin(5 * t + ph)) for i, (x, z, rx, rz, ph) in enumerate(self.BOATS)], "f4")

    def leaves(self, b):
        """Maple leaves on the branch, on the water and falling."""
        t = 2 * np.pi * b / LOOP
        out = [(*x[:4], x[4] + .10 * np.sin(4 * t + i), *x[5:]) for i, x in enumerate(self.branch)]
        land = .7
        for k in range(7):
            q = k + ((b - land) % LOOP) / LOOP
            z = min(q + .10 * np.sin(2.4 * q), 6.999)
            i = max(0, int(z))
            p = self.WAY[i] + (self.WAY[i + 1] - self.WAY[i]) * (z - i)
            out.append((p[0], .02, p[1], .27, 8 + 1.3 * q + .25 * np.sin(2 * np.pi * q), 1., .45 + .35 * np.sin(1.9 * q), .95))
        for t0, (sx, sz), (ex, ez) in ((land, (2.6, -5.9), self.WAY[0]), (9.2, (3.4, -6.1), (2.95, -1.25)),
                                       (18.2, (3., -6.), (2.6, -3.5))):
            s = 1 - ((t0 - b) % LOOP) / 5.2
            y1 = .02 if t0 == land else .23
            if s > 0:
                e = s * s * (3 - 2 * s) * .4 + s * .6
                out.append((sx + (ex - sx) * e + .38 * np.sin(s * 11) * (1 - s), 3.5 + (y1 - 3.5) * s, sz + (ez - sz) * e,
                            .27 * float(ease(0, .14, s)), 1. + s * 7, s ** 3, .45, .95))
            elif t0 != land and (a := (b - t0) % LOOP) < 9:     # landed on a stone, fades after a while
                out.append((ex, y1, ez, .27 * (1 - float(ease(7, 9, a))), 8., 1., .45, .95))
        return np.array(out, "f4")

    def events(self, b):
        """Big ripples: the leaf, two koi coming up, and last the firefly. x, z, radius, strength."""
        ev = []
        for t0, i, pw in ((.7, None, 1.), (8.4, 0, .8), (12.6, 2, .8)):
            a = (b - t0) % LOOP
            if a < 4.2:
                q = (1.2, 0, -3.6) if i is None else self.koi[i].spine(t0, np.linspace(0, 1, 9))[0]
                ev.append((q[0], q[2], a * .62, pw * (1 - a / 4.2) ** 1.5 * min(1, a * 5)))
        ev = (ev + [(0., 0., 0., 0.)] * 5)[:5]
        a = (b - 22.2) % LOOP
        q = self.kiss()
        ev.append((q[0], q[2], a * .62, .95 * (1 - a / 3.4) ** 1.5 * min(1, a * 5)) if a < 3.4 else (0., 0., 0., 0.))
        return np.array(ev, "f4")

    def ear_drop(self, b):
        """a single drop falls on the cat's ear and splashes"""
        if not 4.3 < b < 5.6:
            return None
        ear = self.on_cat(-.70, .33)
        if b < 5:
            return np.array([(*(ear + self.up * 3.0 * ((5 - b) / .8)), .050, 1.9, 1.2)], "f4")
        k = (b - 5) / .6
        return np.array([(*(ear + np.array((1., 0, 0)) * x * k + self.up * (y * k - 1.1 * k * k)),
                          .034 * (1 - .6 * k), 1., 1.1 * (1 - k)) for x, y in ((-.45, .7), (-.15, 1.), (.2, .9), (.5, .6))], "f4")

    def fireflies(self, b, rain):
        t, h = 2 * np.pi * b / LOOP, self.fire
        on = np.clip(.5 + .9 * np.sin(t * np.round(3 + 4 * h[:, 3]) + h[:, 4] * 6.3), 0, 1) * (1 - .85 * rain)
        x = -4.6 + 9.2 * h[:, 0] + .5 * np.sin(t * np.round(1 + 2 * h[:, 5]) + h[:, 1] * 6.3)
        z = -9.5 + 8.5 * h[:, 1] ** 1.3 + .4 * np.cos(2 * t + h[:, 0] * 6.3)
        y = .7 + 1.9 * h[:, 2] + .25 * np.sin(3 * t + h[:, 5] * 6.3)
        return np.stack([x, y, z, .055 + 0 * x, 1 + 0 * x, on * 1.6], 1).astype("f4")

    # ---- drawing
    def draw(self, prog, mesh, inst, fmt, *names):
        b = self.ctx.buffer(inst.tobytes())
        self.ctx.vertex_array(prog, [(mesh, "2f", "g"), (b, fmt + "/i", *names)]).render(moderngl.TRIANGLES, instances=len(inst))

    def draw_koi(self, verts, index):
        fmt = "3f 3f 3f 2f 2f", "p", "n", "d", "uv_", "k_"
        self.ctx.vertex_array(self.p_koi, [(self.ctx.buffer(verts.tobytes()), *fmt)], index).render()

    def draw_fin(self, fin):
        v, (nu, nv) = fin
        self.draw_koi(v, self.ctx.buffer(strip(nu, nv).astype("i4").tobytes()))

    def render(self, t):
        """frame at t seconds, as an (H, W, 3) uint8 array"""
        b = t / T_END * LOOP % LOOP
        st, c, fl = self.st, self.ctx, self.flower
        lp, rain = b / LOOP, float(np.clip((downpour(b) - .12) / .88, 0, 1))
        world, spot, shine, near = self.visitor(b)
        night = 1 + .10 * float(ease(6, 10, b) - ease(13, 15, b))
        lamps = tuple(lantern(b, i) * night for i in (1, 2, 0)) + (lantern(b, 3),)
        dusk = 1 - float(ease(2, 9, b)) + .5 * float(ease(13.5, 17.5, b)) + .5 * float(ease(19, 23.5, b))
        amb = np.array((.80, .88, 1.04)) * (1 - dusk) + np.array((1.18, 1., .88)) * dusk
        halo = float(ease(7, 11, b) - ease(17.5, 21, b)) * (1 + .6 * float(pulse(b)))
        kw = dict(VP=self.vp, iVP=self.ivp, eye=tuple(EYE), lp=lp, rain=rain, dusk=dusk, beat=0., amb=tuple(amb), lamps=lamps,
                  warm=.86 + .34 * (lamps[3] - 1) / .55, halo=halo, fp=spot, fl=near * .85, **acting(b))
        for p in (self.bed[0], self.garden[0], self.rain[0], self.p_koi, self.p_maple, self.p_fly, self.p_drop,
                  self.p_twig, self.p_paint):
            put(p, **kw)
        boats, ev = self.boats(b), self.events(b)
        for p in (self.bed[0], self.garden[0], self.p_koi):
            for k, v in (("boat", boats), ("ev", ev)):
                if k in p:
                    p[k].write(v.tobytes())

        # 1. under water: floor, shadows, koi from deep to shallow
        self.uwf.use()
        c.clear(0, 0, 0, 1)
        self.uwf.depth_mask = True
        c.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.bed[1].render(moderngl.TRIANGLES, 3)
        c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        meshes = [k.mesh(b) for k in self.koi]
        c.enable(moderngl.BLEND)
        put(self.p_koi, shade=1.)
        for body, _ in meshes:
            self.draw_koi(body, self.koi_index)
        put(self.p_koi, shade=0.)
        c.enable(moderngl.DEPTH_TEST)
        for i in np.argsort([k.path[0, 1] for k in self.koi]):
            body, fins = meshes[i]
            self.uwf.depth_mask = False
            for fin in fins[:5]:
                self.draw_fin(fin)
            self.uwf.depth_mask = True
            c.disable(moderngl.BLEND)
            self.draw_koi(body, self.koi_index)
            c.enable(moderngl.BLEND)
            self.uwf.depth_mask = False
            self.draw_fin(fins[5])
        self.uwf.depth_mask = True

        # 2. water surface and garden
        st.begin()
        c.disable(moderngl.BLEND)
        c.enable(moderngl.DEPTH_TEST)
        c.depth_func = "<="
        self.uw[0].use(0)
        self.uw[1].use(1)
        put(self.garden[0], uw=0, uwo=1)
        self.garden[1].render(moderngl.TRIANGLES, 3)
        tube = "3f 3f 3f 4f 2f", "A", "M", "B", "K", "R"
        self.draw(self.p_twig, self.g_tube, self.twig, *tube)

        # 3. the flower; glass petals refract what is behind them
        for p in (self.p_petal, self.p_leaf, self.p_stem):
            put(p, VP=self.vpf, eye=tuple(self.eyef), rain=rain, beat=float(pulse(b)), ph=2 * np.pi * lp)
        self.draw(self.p_leaf, self.g_leaf, fl.leaves, "3f 3f 4f", "C", "N", "P")
        self.draw(self.p_stem, self.g_tube, fl.tubes, *tube)
        c.enable(moderngl.BLEND)
        st.msfbo.depth_mask = False
        st.grab_back()
        st.back.use(0)
        put(self.p_petal, back=0)
        self.draw(self.p_petal, self.g_petal, fl.state(b), "3f 3f 4f 4f 2f", "C", "N", "P", "Q", "E")

        # 4. cat, cup, frog, reeds, maple leaves, fireflies, rain
        self.paint[-3][1] = self.frog - .05 * keys(b, (9.1, 0), (9.25, 1), (9.7, 0))
        self.draw(self.p_paint, self.g_quad, self.paint, "4f 4f", "A", "B")
        self.draw(self.p_maple, self.g_quad, self.leaves(b), "4f 4f", "A", "B")
        flies = np.vstack([self.fireflies(b, rain), np.array([(*world, .085, 1., shine * 2.4)], "f4")])
        self.draw(self.p_fly, self.g_quad, flies, "4f 2f", "A", "B")
        drop = self.ear_drop(b)
        if drop is not None:
            self.draw(self.p_drop, self.g_quad, drop, "4f 2f", "A", "B")
        c.disable(moderngl.DEPTH_TEST)
        self.rain[1].render(moderngl.TRIANGLES, 3)
        c.enable(moderngl.DEPTH_TEST)
        st.msfbo.depth_mask = True
        return st.finish()


# --------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,6,12.4")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sc = Scene()
    print(f"ready in {time.perf_counter() - t0:.1f}s, {sc.gpu}")

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        for s in sorted(float(v) for v in args.snap.split(",")):
            p = os.path.join(args.out, f"koi_pond_{s:05.2f}.png")
            pygame.image.save(pygame.image.frombuffer(sc.render(s).tobytes(), (W, H), "RGB"), p)
            print(f"saved {p}")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t1 = time.perf_counter()
        for i in range(FRAMES):
            proc.stdin.write(sc.render(i / FPS).tobytes())
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{T_END:.1f} s", end="", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("ffmpeg failed")
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    pygame.init()
    scale = args.scale or min(1.0, (pygame.display.Info().current_h - 120) / H)
    win = pygame.display.set_mode((int(W * scale), int(H * scale)))
    pygame.display.set_caption("koi pond")
    clock = pygame.time.Clock()
    start = time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        im = sc.render((time.perf_counter() - start) % T_END)
        surf = pygame.image.frombuffer(im.tobytes(), (W, H), "RGB")
        win.blit(pygame.transform.smoothscale(surf, win.get_size()), (0, 0))
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
