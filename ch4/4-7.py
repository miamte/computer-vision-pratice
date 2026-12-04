"""GrabCut 반복 횟수 1회와 5회를 동일한 마스크로 비교."""
import argparse
import numpy as np
import cv2 as cv

def segment(img, initial_mask, iterations):
    # iterCount=5: GMM 추정과 전경/배경 그래프 컷 갱신 반복 횟수.
    # 1이면 초기 마스크에 크게 의존한다. 5회는 반복적으로 개선될 수 있지만 항상 좋아지는 것은 아니다.
    mask=initial_mask.copy()
    bg=np.zeros((1,65),np.float64)
    fg=np.zeros((1,65),np.float64)
    cv.grabCut(img,mask,None,bg,fg,iterations,cv.GC_INIT_WITH_MASK)
    keep=np.isin(mask,[cv.GC_FGD,cv.GC_PR_FGD])
    return img*keep[:,:,None],keep

def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--output",default="grabcut_comparison.png")
    args=p.parse_args();img=cv.imread(args.image)
    if img is None: raise FileNotFoundError(args.image)
    preview=img.copy(); mask=np.full(img.shape[:2],cv.GC_PR_BGD,dtype=np.uint8)
    def paint(event,x,y,flags,param):
        if event==cv.EVENT_LBUTTONDOWN or (event==cv.EVENT_MOUSEMOVE and flags & cv.EVENT_FLAG_LBUTTON):
            label,color=cv.GC_FGD,(255,0,0)
        elif event==cv.EVENT_RBUTTONDOWN or (event==cv.EVENT_MOUSEMOVE and flags & cv.EVENT_FLAG_RBUTTON):
            label,color=cv.GC_BGD,(0,0,255)
        else: return
        cv.circle(mask,(x,y),9,label,-1);cv.circle(preview,(x,y),9,color,-1)
        cv.imshow("Painting",preview)
    cv.namedWindow("Painting");cv.setMouseCallback("Painting",paint);cv.imshow("Painting",preview)
    print("왼쪽: 전경, 오른쪽: 배경. q를 눌러 비교")
    while cv.waitKey(10)&255 != ord("q"): pass
    if not (np.any(mask==cv.GC_FGD) and np.any(mask==cv.GC_BGD)): raise ValueError("전경과 배경을 모두 표시하세요.")
    a,ma=segment(img,mask,1);b,mb=segment(img,mask,5)
    print("전경 화소 1회:",ma.sum(),"5회:",mb.sum(),"달라진 화소:",np.count_nonzero(ma!=mb))
    result=np.hstack([a,b]);cv.imwrite(args.output,result);cv.imshow("1 iteration | 5 iterations",result);cv.waitKey(0);cv.destroyAllWindows()

if __name__=="__main__": main()
