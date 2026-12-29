import sys; sys.path[:0]=['/tmp/as2-drawing-deps','/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis']
import collision_and_reward as c; import numpy as np
c.body(.3244,0)
for ind in(.5,.6,.7,.8):
    best=[]
    for x in np.arange(.40,.56,.025):
        for z in np.arange(.50,.71,.025):
            p=np.arctan2(z-.4494,x-.098); r=np.hypot(z-.4494,x-.098)
            if not .35<=r<=.70: continue
            for s in c.S+[np.array([0,-1.079,-.488,-.067,0,0])]:
                q,_=c.ik(np.array([x,0,z]),c.Ry(ind-p),s)
                if q is not None and not c.r.hits(q): best.append((min(np.min(q-c.LO),np.min(c.HI-q)),x,z,r,p,q))
    b=max(best,key=lambda v:v[0]); print('ind',ind,'margin %.2f tcp x %.3f z %.3f sphere r %.4f p %.4f tool %.0fdeg q'%(b[0],b[1],b[2],b[3],b[4],np.degrees(ind-b[4])),b[5].round(3))
