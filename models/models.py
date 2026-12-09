import torch
import torch.nn as nn
import math


def timestep_embedding(t,dim):
    half_dim=dim//2      #整除
    emb=math.log(10000)/(half_dim-1)

    emb=torch.exp(torch.arange(half_dim,device=t.device)* -emb)
    emb=t[:,None]*emb[None,:]

    emb=torch.cat([torch.sin(emb),torch.cos(emb)],
                    dim=1
                 )
    return emb

class TimeEmbedding(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.dim=dim
        self.mlp=nn.Sequential(
            nn.Linear(dim,dim*4),
            nn.ReLU(),
            nn.Linear(dim*4,dim)
        )

    def forward(self,t):
        t_emb=timestep_embedding(t,self.dim)
        return self.mlp(t_emb)


class ConvBlock(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,out_channels,3,padding=1)
        self.norm1=nn.BatchNorm2d(out_channels)

        self.time_mlp=nn.Linear(64,out_channels)
        self.relu=nn.ReLU(inplace=True)
        self.conv2=nn.Conv2d(out_channels,out_channels,3,padding=1)
        self.norm2=nn.BatchNorm2d(out_channels)

    def forward(self,x,t_emb):
        h=self.conv1(x)
        h=self.norm1(h)

        time_emb=self.time_mlp(t_emb)[:,:,None,None]
        h=h+time_emb
        h=self.relu(h)
        h=self.conv2(h)
        h=self.norm2(h)
        h=self.relu(h)

        return h

class DownBlock(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv=ConvBlock(in_channels,out_channels)
        self.pool=nn.MaxPool2d(kernel_size=2)

    def forward(self,x,t_emb):
        features=self.conv(x,t_emb)
        down=self.pool(features)

        return features,down

class UpBlock(nn.Module):
    def __init__(self,in_channels,skip_channels,out_channels):
        super().__init__()
        self.up=nn.ConvTranspose2d(
                    in_channels,out_channels,
                    kernel_size=2,stride=2)
        self.conv=ConvBlock(out_channels+skip_channels,out_channels)

    def forward(self,x,skip,t_emb):
        x=self.up(x)
        x=torch.cat([x,skip],dim=1)
        x=self.conv(x,t_emb)

        return x



class UNet(nn.Module):
    def __init__(self):

        super().__init__()
        self.time_embedding=TimeEmbedding(64)

        self.down1=DownBlock(1,32)
        self.down2=DownBlock(32,64)
        self.middle=ConvBlock(64,64)

        self.up1=UpBlock(64,64,32)
        self.up2=UpBlock(32,32,32)
        self.output=nn.Conv2d(32,1,kernel_size=1)

    def forward(self,x,t):
        t_emb=self.time_embedding(t)

        features1,x=self.down1(x,t_emb)
        features2,x=self.down2(x,t_emb)
        x=self.middle(x,t_emb)
        x=self.up1(x,features2,t_emb)
        x=self.up2(x,features1,t_emb)

        return self.output(x)