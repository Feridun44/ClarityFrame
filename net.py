import torch
from torch import nn
import torch.nn.functional as F
class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(1,32,5,padding=2),nn.LeakyReLU(.1),
            nn.Conv2d(32,32,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(32,32,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(32,24,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(24,4,3,padding=1),nn.PixelShuffle(2))
    def forward(self,x):
        band=x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
        return self.body(band)
