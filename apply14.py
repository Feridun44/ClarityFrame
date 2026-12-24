from net import Detail,torch
import numpy as np,cv2 as cv,sys
cv.setNumThreads(3)
class Restorer:
    def __init__(self):
        self.device='mps' if torch.backends.mps.is_available() else 'cpu'
        self.net=Detail()
        self.net.load_state_dict(torch.load('detail14.pt',map_location='cpu',weights_only=True))
        self.net.eval().to(self.device,memory_format=torch.channels_last)
    @torch.inference_mode()
    def correction(self,a):
        t=torch.from_numpy(a.copy()).to(self.device,dtype=torch.float32)
        d=self.net(((t-128)/32)[None,None])[0,0].cpu().numpy()*32
        # Preserve exposure and limit the model near low-texture areas.
        d-=cv.GaussianBlur(d,(0,0),3.4)
        k=np.ones((5,5),np.uint8)
        span=cv.dilate(a,k)-cv.erode(a,k)
        limit=cv.resize(np.minimum(26,span.astype('f')*.38),(1696,960))
        return np.clip(d,-limit,limit)
def enlarge(a):
    return cv.resize(a,(1696,960),interpolation=cv.INTER_CUBIC)
def process(path,strength):
    m=Restorer()
    v=cv.VideoCapture(path)
    while True:
        ok,x=v.read()
        if not ok:break
        if x.shape!=(480,848,3):raise ValueError('expected 848x480')
        y=cv.cvtColor(x,cv.COLOR_BGR2YCrCb)
        z=enlarge(y)
        d=m.correction(y[:,:,0])
        z[:,:,0]=np.rint(np.clip(z[:,:,0]+d*strength,0,255))
        b=cv.cvtColor(z,cv.COLOR_YCrCb2BGR)
        sys.stdout.buffer.write(cv.resize(b,(1920,1088),interpolation=cv.INTER_LANCZOS4)[4:-4])
if __name__=='__main__':process(sys.argv[1],float(sys.argv[2]))
