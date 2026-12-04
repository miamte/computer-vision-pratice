"""ViT 영상 분류."""
import argparse,torch
from PIL import Image
from transformers import AutoImageProcessor,ViTForImageClassification
def main():
    p=argparse.ArgumentParser();p.add_argument("images",nargs="+");a=p.parse_args()
    name="google/vit-base-patch16-224";processor=AutoImageProcessor.from_pretrained(name);model=ViTForImageClassification.from_pretrained(name).eval()
    imgs=[Image.open(f).convert("RGB") for f in a.images]
    with torch.no_grad():p=model(**processor(images=imgs,return_tensors="pt")).logits.softmax(-1)
    for f,prob in zip(a.images,p):
        i=int(prob.argmax());print(f,model.config.id2label[i],f"{float(prob[i]):.2%}")
if __name__=="__main__":main()
