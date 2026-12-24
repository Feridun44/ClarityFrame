import numpy as np,cv2 as cv,sys
from align14 import align
cv.setNumThreads(3)
TEST=((96,119),(192,234),(315,357),(380,433))
def held(n):return any(a<=n<b for a,b in TEST)
def read(path):
    v=cv.VideoCapture(path)
    for n in range(433):
        ok,x=v.read()
        if not ok:raise EOFError(n)
        yield cv.cvtColor(x,cv.COLOR_BGR2YCrCb)[:,:,0].copy()
if __name__=='__main__':
    rng=np.random.default_rng(141)
    xs=[];ys=[];ws=[];ids=[]
    for i,(lo,hi) in enumerate(zip(read(sys.argv[1]),read(sys.argv[2]))):
        if i%2 or held(i):continue
        target,weight=align(lo,hi)
        for _ in range(100):
            a=rng.integers(5,435);b=rng.integers(5,803)
            s=lo[a:a+40,b:b+40]
            t=target[2*a:2*a+80,2*b:2*b+80]
            w=weight[a:a+40,b:b+40]
            if w.mean()<.38 or s.std()<4:continue
            if rng.random()<.23:
                # Small aligned self-supervised subset for fast edges.
                k=int(rng.choice([1,3,5]))
                t0=cv.GaussianBlur(t,(5,5),.85)
                t0=cv.blur(t0,(k,1) if rng.random()<.5 else (1,k))
                s=np.clip(cv.resize(t0,(40,40),interpolation=cv.INTER_AREA),0,255).astype('uint8')
            xs.append(s.copy());ys.append(np.rint(np.clip(t,0,255)).astype('uint8'))
            ws.append(w.copy());ids.append(i)
        if i%40==0:print(i,len(xs),flush=True)
    print(len(xs),len(set(ids)),flush=True)
    np.savez('training.npz',x=xs,y=ys,w=ws,ids=ids)
