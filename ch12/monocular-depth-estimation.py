"""단안 깊이 추정: Depth Anything."""
import argparse
from PIL import Image
from transformers import pipeline
def main():
    p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("--output",default="depth.png");a=p.parse_args()
    image=Image.open(a.image).convert("RGB")
    estimate=pipeline("depth-estimation",model="LiheYoung/depth-anything-small-hf")
    result=estimate(image);result["depth"].save(a.output);print("저장:",a.output)
if __name__=="__main__":main()
