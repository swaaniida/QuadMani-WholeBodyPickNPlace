import torch,numpy as np,sys
a,b=[torch.load('%s/%s/runs/id/model_6.pt'%(sys.argv[1],d),map_location='cpu') for d in('old','new')]
n=0; bad=[]
def cmp(x,y,p=''):
    global n
    if torch.is_tensor(x):
        n+=1
        if not torch.equal(x,y): bad.append(p)
    elif isinstance(x,np.ndarray):
        n+=1
        if not np.array_equal(x,y): bad.append(p)
    elif isinstance(x,dict):
        if x.keys()!=y.keys(): bad.append(p+' keys'); return
        for k in x: cmp(x[k],y[k],p+'/'+str(k))
    elif isinstance(x,(list,tuple)):
        if len(x)!=len(y): bad.append(p+' len'); return
        for k,(i,j) in enumerate(zip(x,y)): cmp(i,j,p+'/%d'%k)
    elif x!=y: bad.append(p)
cmp(a,b); bad=[x for x in bad if x!='/tot_time']
print('arrays compared',n,'keys',list(a),'different (besides time):',bad); sys.exit(bool(bad) or n<20)
