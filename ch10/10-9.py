"""BlazePose: 영상/사진에서 자세 추정 후 랜드마크 정보 출력."""
import argparse
import cv2 as cv
import mediapipe as mp
def analyze(frame,pose):
    result=pose.process(cv.cvtColor(frame,cv.COLOR_BGR2RGB))
    if result.pose_landmarks:
        # 33개 랜드마크의 각 위치는 x,y,z인 3차원 좌표. visibility는 별도의 가시성 점수다.
        for i,lm in enumerate(result.pose_landmarks.landmark):
            print(f"{i:02d} x={lm.x:.4f}, y={lm.y:.4f}, z={lm.z:.4f}, visibility={lm.visibility:.4f}")
        mp.solutions.drawing_utils.draw_landmarks(frame,result.pose_landmarks,mp.solutions.pose.POSE_CONNECTIONS)
    else:print("랜드마크 없음")
    return frame
def main():
    p=argparse.ArgumentParser();p.add_argument("files",nargs="+");p.add_argument("--video",action="store_true");a=p.parse_args()
    from pathlib import Path
    with mp.solutions.pose.Pose(static_image_mode=not a.video,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
        for file in a.files:
            if not a.video:
                frame=cv.imread(file)
                if frame is None:raise FileNotFoundError(file)
                cv.imwrite(Path(file).stem+"_pose.jpg",analyze(frame,pose));continue
            cap=cv.VideoCapture(file)
            if not cap.isOpened():raise FileNotFoundError(file)
            while True:
                ok,frame=cap.read()
                if not ok:break
                cv.imshow("BlazePose",analyze(frame,pose))
                if cv.waitKey(1)&255==ord("q"):break
            cap.release()
    cv.destroyAllWindows()
if __name__=="__main__":main()
