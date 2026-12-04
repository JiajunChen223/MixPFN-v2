"""Frozen query routing and label-preserving support perturbation."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def features(x):
    x=x.astype('float64')
    rms=np.sqrt(np.mean(x*x,axis=1)).clip(1e-8)
    f=[]
    for lag in (1,3,8,16):
        resid=x[:,:-2*lag]+x[:,2*lag:]-2*x[:,lag:-lag]
        for part in np.array_split(resid,4,axis=1):
            f.append(np.log(np.median(abs(part),axis=1)/rms+1e-8))
    return np.stack(f,axis=1)

def gates(train,groups):
    x=train.astype('float64')
    f=features(x)
    w=np.array([1/(groups==g).sum() for g in groups])
    med=np.median(f,axis=0);spread=np.maximum(np.median(abs(f-med),axis=0)*1.4826,.15)
    def rough(z):return ((z-med)/spread)[:,:4].mean(1)
    t=np.quantile(rough(f),.90)
    # Synthetic perturbation presence is the sole supervision for this gate.
    fe=[f]; labels=[np.zeros(len(x))]; weights=[w*4]
    rng=np.random.default_rng(39847)
    for j in range(4):
        e=rng.normal(size=x.shape)
        if j%2:e=gaussian_filter1d(e,rng.uniform(1.,4.),axis=1)
        e*=np.sqrt(np.mean(x*x,1,keepdims=True)/np.maximum(np.mean(e*e,1,keepdims=True),1e-12))*10**(-rng.uniform(20,44,(len(x),1))/20)
        fe.append(features(x+e));labels.append(np.ones(len(x)));weights.append(w)
    F=np.concatenate(fe);ww=np.concatenate(weights)
    scaler=StandardScaler().fit(F,sample_weight=ww)
    clf=LogisticRegression(C=1,max_iter=300).fit(scaler.transform(F),np.concatenate(labels),sample_weight=ww)
    def route(raw):
        z=features(raw);p=clf.predict_proba(scaler.transform(z))[:,1]
        return {'roughness':(rough(z)>t).astype(float),'multiscale':(p>=.5).astype(float),
                'three_levels':np.where(p<.25,0.,np.where(p>.75,1.,.5))}
    return route

def spsa(t,mu,sd):
    x=t['raw'].astype('float64');groups=t['groups'];rng=np.random.default_rng(8912)
    weight=np.array([1/(groups==g).sum() for g in groups]);weight/=weight.sum()
    basis=np.linalg.svd((x-weight@x)*np.sqrt(weight[:,None]),full_matrices=False)[2][:4]
    extra=t['raw'].copy()
    for i,row in enumerate(t['raw']):
        snr=rng.uniform(20,42);e=rng.normal(size=(1,len(row)))
        if i%2==0:e=gaussian_filter1d(e,rng.uniform(1,4),axis=1)
        extra[i]=row+e[0]/np.sqrt((e*e).mean())*np.sqrt((row*row).mean())*10**(-snr/20)
    ex=((extra.astype('float64')-mu)/sd).astype('float32')
    d=(ex.astype('float64')*sd+mu).astype('float32').astype('float64')-x
    r=d-(d@basis.T)@basis
    r*=np.linalg.norm(d,axis=1,keepdims=True)/np.linalg.norm(r,axis=1,keepdims=True).clip(1e-12)
    ex=((x+r-mu)/sd).astype('float32')
    return dict(t,X=np.concatenate([t['X'],ex]),raw=np.concatenate([t['raw'],(ex.astype('float64')*sd+mu).astype('float32')]),
        Y=np.tile(t['Y'],(2,1)),groups=np.tile(groups,2),row_ids=np.concatenate([t['row_ids'],np.char.add(t['row_ids'].astype(str),'_copy')]))
