# 컴퓨터비전 실습 과제

강의 자료: [교수님 예제](https://github.com/hsmu-jeongeun/computer-vision-practice). 과제별 입력 경로를 명령행 인수로 받아 실행하도록 작성했다. 원래 저장소의 ch5 예제와 프로젝트는 변경하지 않았다.

|장|실습|실행 예시|
|---|---|---|
|2|마우스 도형 그리기|`python ch2/2-7.py image.jpg`|
|3|ROI 보간|`python ch3/3-8.py rose.png`|
|4|GrabCut 1/5회 비교|`python ch4/4-7.py soccer.jpg`|
|5|교통 표지판 인식|`python ch5/5-4-traffic-sign.py sign.jpg street.jpg`|
|6|특수 효과 선택 버튼|`python ch6/6-6.py`|
|8|견종 인식|`python ch8/8-8.py model.keras class_names.json dog.jpg`|
|9|YOLO 비교|`python ch9/9-1.py image.jpg --weights ch9`, `python ch9/9-2.py video.mp4 --weights ch9`|
|10|얼굴/자세와 3D 랜드마크|`python ch10/10-4.py face.jpg`, `python ch10/10-9.py baseball1.jpg fall1.jpg`|
|11|ViT/DETR/CLIP|`python ch11/11-3.py image.jpg`, `python ch11/11-4.py image.jpg`, `python ch11/11-5.py image.jpg`|
|12|Depth Anything/VGGT/Viser|`python ch12/monocular-depth-estimation.py photo.jpg`, `python ch12/vggt-example.py photo1.jpg photo2.jpg`, `python ch12/view_viser.py scene.ply`|
|13|AE/VAE 보간|`python ch13/13-9.py --epochs 5`|

## 환경
Python 3.10~3.12 가상환경 권장. GUI는 opencv-contrib-python, numpy, PyQt5; 8장은 tensorflow; 10장은 mediapipe 0.10.14; 11~13장은 torch, torchvision, transformers, matplotlib, Pillow, scipy, timm, viser 및 공식 VGGT 패키지가 필요하다. 자료 이미지, 학습한 DenseNet 모델과 클래스 목록, YOLOv3/tiny cfg 및 weights/coco_names.txt, VGGT 모델 및 사진은 강의 자료에 안내된 곳에서 준비한다. 모델/사진이 없는 환경에서는 실제 추론 결과를 생성할 수 없다.

## 검증 상태
코드는 요구사항에 맞게 작성했다. 실제 이미지·영상·가중치 및 GUI가 필요한 실습은 실행 환경을 구성한 후 실행하여 출력 파일과 관찰 결과를 확인해야 한다. 실행하지 않은 결과는 첨부하지 않았다.

견종 모델이 없을 때: `python ch8/8-7.py /path/to/StanfordDogs/Images --epochs 5`로 실제 학습하고 생성된 모델과 라벨을 사용한다.
