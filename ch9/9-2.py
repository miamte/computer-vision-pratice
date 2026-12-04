"""동일 영상에 YOLO 두 모델을 적용해 FPS 비교."""
import argparse,importlib.util,time
from pathlib import Path
import cv2 as cv
def main():
    spec=importlib.util.spec_from_file_location("yolo",Path(__file__).with_name("9-1.py"))
    yolo=importlib.util.module_from_spec(spec);spec.loader.exec_module(yolo)
    p=argparse.ArgumentParser();p.add_argument("video");p.add_argument("--weights",default="ch9");p.add_argument("--frames",type=int,default=120);p.add_argument("--show",action="store_true");a=p.parse_args()
    for variant in ("yolov3","yolov3-tiny"):
        model,labels=yolo.load_yolo(a.weights,variant);cap=cv.VideoCapture(a.video)
        if not cap.isOpened():raise FileNotFoundError(a.video)
        n=0;total=0;start=time.perf_counter()
        while n<a.frames:
            ok,frame=cap.read()
            if not ok:break
            result,k=yolo.detect(frame,model,labels);total+=k;n+=1
            if a.show:
                cv.imshow(variant,result)
                if cv.waitKey(1)&255==ord("q"):break
        cap.release();print(variant,"frames",n,"FPS",n/max(1e-6,time.perf_counter()-start),"detections",total)
    cv.destroyAllWindows()
if __name__=="__main__":main()
