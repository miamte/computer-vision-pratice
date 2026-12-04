"""VGGT에서 생성한 ASCII PLY를 Viser로 확인한다."""
import argparse,time
import numpy as np
def load_ply(path):
    with open(path,encoding="ascii") as f:
        for line in f:
            if line.strip()=="end_header":break
        rows=np.loadtxt(f,ndmin=2)
    return rows[:,:3],np.clip(rows[:,3:6],0,255).astype(np.uint8)
def main():
    import viser
    p=argparse.ArgumentParser();p.add_argument("ply");a=p.parse_args()
    points,colors=load_ply(a.ply)
    server=viser.ViserServer(host="127.0.0.1",port=8080)
    server.scene.add_point_cloud("/reconstructed",points=points,colors=colors,point_size=.005)
    print("http://localhost:8080")
    try:
        while True:time.sleep(1)
    except KeyboardInterrupt:pass
if __name__=="__main__":main()
