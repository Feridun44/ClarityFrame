from apply14 import Restorer,cv,np,sys
def add(y,d):
    # Suppress disagreements with the existing edges and protect near-black and clipped tones.
    a=y.astype('f')
    detail=a-cv.GaussianBlur(a,(0,0),3)
    corr=cv.blur(detail*d,(7,7))
    gate=np.clip(corr/(cv.blur(d*d,(7,7))+2),0,1)
    tone=np.clip((a-18)/22,0,1)*np.clip((233-a)/32,0,1)
    change=np.clip(.83*d,-10,10)*gate*tone
    k=np.ones((9,9),np.uint8)
    out=np.clip(a+change,cv.erode(y,k).astype('f')-1,cv.dilate(y,k).astype('f')+1)
    return np.rint(np.clip(out,0,255)).astype('uint8')
if __name__=='__main__':
    net=Restorer()
    src=cv.VideoCapture(sys.argv[1])
    for i in range(361):
        raw=sys.stdin.buffer.read(3110400)
        if len(raw)!=3110400:raise EOFError(i)
        y=np.frombuffer(raw,np.uint8,2073600).reshape(1080,1920)
        a=cv.cvtColor(src.read()[1],cv.COLOR_BGR2GRAY)
        d=cv.resize(net.correction(a),(1920,1088),interpolation=cv.INTER_CUBIC)[4:-4]
        sys.stdout.buffer.write(add(y,d))
        sys.stdout.buffer.write(raw[2073600:])
