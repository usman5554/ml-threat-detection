"""Privacy-aware ML threat detection demo. Aggregate flow statistics only."""
import numpy as np, torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
FEATURES=["duration","bytes_in","bytes_out","packets","distinct_ports","failed_logins","hour_of_day","protocol_tcp"]
def make_data(n=4000,seed=42):
    rng=np.random.default_rng(seed)
    normal=rng.normal(0,1,(n,len(FEATURES))); attack=rng.normal(0,1,(n//4,len(FEATURES)))
    attack[:,4]+=3.0; attack[:,5]+=2.5; attack[:,2]+=2.0
    X=np.vstack([normal,attack]).astype(np.float32); y=np.array([0]*n+[1]*(n//4),dtype=np.int64)
    return X,y
class Detector(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2))
    def forward(self,x): return self.net(x)
def main():
    X,y=make_data(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=1)
    model=Detector(X.shape[1]); opt=torch.optim.Adam(model.parameters(),lr=0.01); loss_fn=nn.CrossEntropyLoss()
    xt,yt=torch.tensor(Xtr),torch.tensor(ytr)
    for epoch in range(60):
        opt.zero_grad(); loss=loss_fn(model(xt),yt); loss.backward(); opt.step()
    with torch.no_grad(): pred=model(torch.tensor(Xte)).argmax(1).numpy()
    print(classification_report(yte,pred,target_names=["normal","attack"]))
if __name__=="__main__": main()
