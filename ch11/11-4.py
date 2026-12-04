"""DETR 물체 검출. 신뢰도 임계값과 오류를 관찰한다."""
import argparse,torch
from PIL import Image,ImageDraw
from transformers import DetrImageProcessor,DetrForObjectDetection
def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--threshold",type=float,default=.7);a=p.parse_args()
    img=Image.open(a.image).convert("RGB");name="facebook/detr-resnet-50";proc=DetrImageProcessor.from_pretrained(name);model=DetrForObjectDetection.from_pretrained(name).eval()
    with torch.no_grad():out=model(**proc(images=img,return_tensors="pt"))
    res=proc.post_process_object_detection(out,threshold=a.threshold,target_sizes=torch.tensor([[img.height,img.width]]))[0]
    draw=ImageDraw.Draw(img)
    for score,label,box in zip(res["scores"],res["labels"],res["boxes"]):
        name=model.config.id2label[int(label)];xy=box.tolist();draw.rectangle(xy,outline="red",width=3);draw.text(tuple(xy[:2]),f"{name} {score:.2f}",fill="red")
        print(name,score.item(),xy)
    img.save("detr_result.png")
    # 임계값이 높으면 오검출을 줄일 수 있지만 작은/가려진 객체가 누락될 수 있다.
    # 검출 결과는 실제 출력과 원본을 비교해 확인해야 정확도와 오류를 판단할 수 있다.
if __name__=="__main__":main()
