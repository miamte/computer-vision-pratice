"""DenseNet121 전이학습으로 저장한 견종 분류 모델의 예측 에이전트."""
import argparse,json
from pathlib import Path
import numpy as np

def predict(model, labels, image):
    from tensorflow.keras.utils import load_img,img_to_array
    # 모델 입력 크기, 전처리 방식, 클래스 순서는 학습 모델과 동일해야 한다.
    height,width=model.input_shape[1:3]
    x=img_to_array(load_img(image,target_size=(height,width)))
    # 교수님 8-7 모델 내부에 Rescaling(1/255)이 있으므로 여기서는 0~255 그대로 넣는다.
    result=np.asarray(model.predict(x[None],verbose=0))[0]
    if len(result)!=len(labels):raise ValueError("모델 출력 수와 학습 클래스 이름 수가 일치하지 않습니다.")
    i=int(np.argmax(result));return labels[i],float(result[i])

def main():
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("labels",help="학습 데이터셋 class_names를 저장한 JSON");p.add_argument("image")
    a=p.parse_args()
    from tensorflow.keras.models import load_model
    model=load_model(a.model,compile=False)
    labels=json.loads(Path(a.labels).read_text(encoding="utf-8"))
    name,confidence=predict(model,labels,a.image)
    print(f"견종: {name}, 추론 확률: {confidence:.2%}")

if __name__=="__main__":main()
