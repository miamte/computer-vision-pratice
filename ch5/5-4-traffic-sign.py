"""지역특징 과제: 표지판 모델을 장면에서 SIFT + RANSAC으로 찾는다."""
import argparse
import cv2 as cv
import numpy as np

def match_sign(template,scene):
    sift=cv.SIFT_create()
    k1,d1=sift.detectAndCompute(cv.cvtColor(template,cv.COLOR_BGR2GRAY),None)
    k2,d2=sift.detectAndCompute(cv.cvtColor(scene,cv.COLOR_BGR2GRAY),None)
    if d1 is None or d2 is None or len(d2)<2: raise ValueError("특징점 부족")
    pairs=cv.BFMatcher(cv.NORM_L2).knnMatch(d1,d2,k=2)
    good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<0.7*b.distance]
    if len(good)<4: raise ValueError(f"일치점 부족: {len(good)}")
    src=np.float32([k1[m.queryIdx].pt for m in good]);dst=np.float32([k2[m.trainIdx].pt for m in good])
    H,inliers=cv.findHomography(src,dst,cv.RANSAC,5.0)
    if H is None or int(inliers.sum())<4: raise ValueError("호모그래피 추정 실패")
    h,w=template.shape[:2]
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]).reshape(-1,1,2)
    result=scene.copy()
    cv.polylines(result,[np.int32(cv.perspectiveTransform(corners,H))],True,(0,255,0),3)
    return cv.drawMatches(template,k1,result,k2,good,None,matchesMask=inliers.ravel().tolist()),int(inliers.sum())

def main():
    p=argparse.ArgumentParser();p.add_argument("template");p.add_argument("scene");p.add_argument("--output",default="sign_matches.jpg")
    a=p.parse_args();t=cv.imread(a.template);s=cv.imread(a.scene)
    if t is None or s is None: raise FileNotFoundError("표지판 모델 및 장면 이미지 경로를 확인하세요.")
    result,n=match_sign(t,s);cv.imwrite(a.output,result);print("RANSAC inliers:",n)

if __name__=="__main__":main()
