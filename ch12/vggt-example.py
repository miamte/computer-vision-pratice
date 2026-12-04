"""VGGT 3D 재구성: 개인 사진들의 포인트맵과 RGB 색을 PLY로 저장."""
import argparse
import numpy as np
from pathlib import Path

def export_ply(path,xyz,rgb):
    xyz=np.asarray(xyz).reshape(-1,3);rgb=np.asarray(rgb).reshape(-1,3)
    if len(xyz)!=len(rgb):raise ValueError("포인트-색 개수 불일치")
    valid=np.isfinite(xyz).all(axis=1);xyz=xyz[valid];rgb=np.clip(rgb[valid],0,255).astype(np.uint8)
    with open(path,"w",encoding="ascii") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f,np.column_stack([xyz,rgb]),fmt=["%.6f","%.6f","%.6f","%d","%d","%d"])
    return len(xyz)

def main():
    p=argparse.ArgumentParser();p.add_argument("images",nargs="+");p.add_argument("--output",default="scene.ply");p.add_argument("--max-points",type=int,default=200000);a=p.parse_args()
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images=load_and_preprocess_images(a.images).to(device)
    with torch.inference_mode():
        if device=="cuda":
            with torch.autocast("cuda",dtype=torch.float16):pred=model(images)
        else:pred=model(images)
    points=pred["world_points"][0].detach().float().cpu().numpy()
    colors=images.detach().float().cpu().permute(0,2,3,1).numpy()*255
    xyz=points.reshape(-1,3);rgb=colors.reshape(-1,3)
    stride=max(1,int(np.ceil(len(xyz)/a.max_points)))
    count=export_ply(a.output,xyz[::stride],rgb[::stride])
    print("예측 속성:",{k:tuple(v.shape) for k,v in pred.items() if hasattr(v,"shape")})
    print("PLY:",count,"points",a.output)
if __name__=="__main__":main()
