"""MNIST AE/VAE 잠재 공간 보간 과제. 동일 두 샘플, alpha=0.0~1.0."""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

class AutoEncoder(nn.Module):
    def __init__(self,variational):
        super().__init__();self.variational=variational
        self.encoder=nn.Sequential(nn.Flatten(),nn.Linear(784,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU())
        self.mu=nn.Linear(256,2);self.logvar=nn.Linear(256,2)
        self.decoder=nn.Sequential(nn.Linear(2,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,784),nn.Sigmoid())
    def encode(self,x):
        h=self.encoder(x);return self.mu(h),self.logvar(h)
    def decode(self,z):return self.decoder(z).reshape(-1,1,28,28)
    def forward(self,x):
        mu,lv=self.encode(x);z=mu+torch.exp(.5*lv)*torch.randn_like(mu) if self.variational else mu
        return self.decode(z),mu,lv

def train(model,loader,epochs,device):
    model.to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    for epoch in range(epochs):
        total=0;n=0
        for x,_ in loader:
            x=x.to(device);out,mu,lv=model(x);loss=F.binary_cross_entropy(out,x,reduction="sum")
            if model.variational:loss+=-.5*torch.sum(1+lv-mu.square()-lv.exp())
            opt.zero_grad();loss.backward();opt.step();total+=loss.item();n+=len(x)
        print("VAE" if model.variational else "AE",epoch+1,total/n)
    return model.eval()

def main():
    p=argparse.ArgumentParser();p.add_argument("--epochs",type=int,default=5);p.add_argument("--output",default="ae_vae_interpolation.png");a=p.parse_args()
    torch.manual_seed(0)
    device="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    trainset=MNIST("./data",train=True,download=True,transform=ToTensor());test=MNIST("./data",train=False,download=True,transform=ToTensor())
    loader=DataLoader(trainset,batch_size=128,shuffle=True)
    models=[train(AutoEncoder(v),loader,a.epochs,device) for v in (False,True)]
    i,j=0,next(k for k in range(1,len(test)) if test[k][1]!=test[0][1])
    endpoints=torch.stack([test[i][0],test[j][0]]).to(device)
    alpha=torch.linspace(0,1,11,device=device).reshape(-1,1)
    fig,axes=plt.subplots(2,11,figsize=(16,4))
    with torch.no_grad():
        for row,model in enumerate(models):
            z=model.encode(endpoints)[0] # VAE에서는 평균을 사용해 재현 가능한 경로 생성
            points=(1-alpha)*z[0]+alpha*z[1]
            assert len(points)==11
            recon=model.decode(points).cpu()
            for k,ax in enumerate(axes[row]):
                ax.imshow(recon[k,0],cmap="gray");ax.set_title(f"{k/10:.1f}");ax.axis("off")
                if k==0:ax.text(-.35,.5,["AE","VAE"][row],transform=ax.transAxes)
    # AE는 재구성 오차만 최소화하므로 잠재 공간에 빈 영역이 있을 수 있다.
    # VAE의 KL 정규화는 연속적인 분포에 가까워지도록 유도해 보간이 부드러울 가능성이 높다.
    # 실제 어느 쪽이 더 자연스러운지는 생성된 그림을 확인해 판단한다.
    fig.tight_layout();fig.savefig(a.output,dpi=150);print("저장:",a.output)
if __name__=="__main__":main()
