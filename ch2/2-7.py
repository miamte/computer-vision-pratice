"""왼쪽 클릭: 직사각형, 오른쪽 클릭: 원. 원본 예제 2-7 응용."""
import argparse
import cv2 as cv
import numpy as np

def draw_shape(image, event, x, y):
    if event == cv.EVENT_LBUTTONDOWN:
        cv.rectangle(image, (x, y), (x+100, y+100), (0,0,255), 2)
    elif event == cv.EVENT_RBUTTONDOWN:
        cv.circle(image, (x,y), 50, (255,0,0), 2)
    return image

def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", nargs="?")
    args = p.parse_args()
    image = cv.imread(args.image) if args.image else np.full((500,700,3), 255, np.uint8)
    if image is None:
        raise FileNotFoundError(args.image)
    cv.namedWindow("Drawing")
    def callback(event,x,y,flags,param):
        draw_shape(image,event,x,y)
        cv.imshow("Drawing",image)
    cv.setMouseCallback("Drawing",callback)
    cv.imshow("Drawing",image)
    while cv.waitKey(20) & 255 not in (ord("q"),27):
        pass
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
