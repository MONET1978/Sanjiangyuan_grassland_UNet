import torch


device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


print(device)


x=torch.rand(1000,1000).to(device)

y=torch.matmul(x,x)

print(y.shape)