"""마우스로 지정한 ROI를 세 가지 보간 방법으로 확대한다."""
import cv2 as cv
import argparse

def interpolate(img, roi, scale=5):
    x,y,w,h = map(int,roi)
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x+w > img.shape[1] or y+h > img.shape[0]:
        raise ValueError("유효한 이미지 영역을 지정하세요.")
    patch = img[y:y+h,x:x+w].copy()
    # 최근접은 빠르지만 계단 현상, 선형/삼차는 주변 화소를 사용해 부드럽게 확대한다.
    return {name:cv.resize(patch,None,fx=scale,fy=scale,interpolation=mode)
            for name,mode in [("nearest",cv.INTER_NEAREST),("bilinear",cv.INTER_LINEAR),("bicubic",cv.INTER_CUBIC)]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("image")
    args=p.parse_args()
    img=cv.imread(args.image)
    if img is None: raise FileNotFoundError(args.image)
    roi=cv.selectROI("Original",img,showCrosshair=True,fromCenter=False)
    cv.destroyWindow("Original")
    if roi[2] and roi[3]:
        for name,patch in interpolate(img,roi).items(): cv.imshow(name,patch)
        cv.waitKey(0)
    cv.destroyAllWindows()

if __name__=="__main__": main()
