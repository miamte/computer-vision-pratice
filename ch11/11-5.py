"""CLIP 영상-문장 유사도 비교."""
import argparse,torch
from PIL import Image
from transformers import CLIPProcessor,CLIPModel
def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("captions",nargs="*",default=["Two horses are running on grass","Students are eating","Croquet playing on horses","Golf playing on horses"]);a=p.parse_args()
    name="openai/clip-vit-base-patch32";proc=CLIPProcessor.from_pretrained(name);model=CLIPModel.from_pretrained(name).eval()
    img=Image.open(a.image).convert("RGB")
    with torch.no_grad():probs=model(**proc(images=img,text=a.captions,return_tensors="pt",padding=True)).logits_per_image.softmax(-1)[0]
    for text,p in zip(a.captions,probs):print(text,f"{float(p):.2%}")
if __name__=="__main__":main()
