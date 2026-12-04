"""YOLOv3 및 YOLOv3-tiny 이미지 추론 비교 (강의 ch9 예제 응용)."""
import argparse,time
from pathlib import Path
import cv2 as cv
import numpy as np

def load_yolo(directory,variant):
    root=Path(directory); labels=(root/"coco_names.txt").read_text().splitlines()
    model=cv.dnn.readNet(str(root/(variant+".weights")),str(root/(variant+".cfg")))
    return model,labels

def detect(img,model,labels,threshold=.3):
    h,w=img.shape[:2];model.setInput(cv.dnn.blobFromImage(img,1/255,(416,416),swapRB=True,crop=False))
    out=model.forward(model.getUnconnectedOutLayersNames());boxes=[];scores=[];ids=[]
    for layer in out:
        for row in layer:
            k=int(np.argmax(row[5:]));conf=float(row[4]*row[5+k])
            if conf<threshold:continue
            cx,cy,bw,bh=row[:4]*[w,h,w,h]
            boxes.append([int(cx-bw/2),int(cy-bh/2),int(bw),int(bh)]);scores.append(conf);ids.append(k)
    kept=np.asarray(cv.dnn.NMSBoxes(boxes,scores,threshold,.45)).reshape(-1) if boxes else []
    result=img.copy()
    for i in kept:
        x,y,bw,bh=boxes[i];cv.rectangle(result,(x,y),(x+bw,y+bh),(0,255,0),2)
        cv.putText(result,f"{labels[ids[i]]} {scores[i]:.2f}",(x,max(15,y-5)),cv.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    return result,len(kept)

def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--weights",default="ch9");a=p.parse_args()
    img=cv.imread(a.image)
    if img is None: raise FileNotFoundError(a.image)
    # YOLOv3는 더 깊은 특징 추출/다중 스케일로 검출력에 유리하고, tiny는 연산량을 줄여 실시간/저사양에 유리하다.
    # 실제 검출 수와 시간을 동일 입력, 임계값으로 비교한다.
    for variant in ("yolov3","yolov3-tiny"):
        model,labels=load_yolo(a.weights,variant);start=time.perf_counter()
        result,n=detect(img,model,labels);elapsed=time.perf_counter()-start
        cv.imwrite(variant+"_result.jpg",result);print(variant,n,"objects",round(elapsed,3),"s")
if __name__=="__main__":main()
