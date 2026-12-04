"""MediaPipe BlazeFace 예제: 얼굴 위치 검출, 개인 식별은 하지 않는다."""
import argparse
import cv2 as cv
import mediapipe as mp
def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--output",default="face_result.jpg");a=p.parse_args()
    img=cv.imread(a.image)
    if img is None:raise FileNotFoundError(a.image)
    with mp.solutions.face_detection.FaceDetection(model_selection=1,min_detection_confidence=.5) as model:
        res=model.process(cv.cvtColor(img,cv.COLOR_BGR2RGB))
        for d in res.detections or []:mp.solutions.drawing_utils.draw_detection(img,d)
        print("검출 수:",len(res.detections or []))
    cv.imwrite(a.output,img)
if __name__=="__main__":main()
