
import torch.nn as nn
import torch
import matplotlib.pyplot as plt

torch.manual_seed(1)

z = torch.arange(-100,100, 0.1).view(-1,1)

print("The tensor: ", z)

sig = nn.Sigmoid()

yhat = sig(z)

plt.plot(z.numpy(),yhat.numpy())
plt.xlabel("z")
plt.ylabel("yhat")
#plt.show()

yhat = torch.sigmoid(z)
plt.plot(z.numpy(),yhat.numpy())
#plt.show()

x = torch.tensor([[1.0]])
X = torch.tensor([[1.0],[100]])
print('x = ', x)
print('X = ', X)

model = nn.Sequential(nn.Linear(1,1), nn.Sigmoid())

print("list(model.parameters()):\n ", list(model.parameters()))
print("\nmodel.state_dict():\n ", model.state_dict())

yhat = model(x)
print("The prediction: ", yhat)

yhat = model(X)
print("The prediction: ", yhat)


class LogisticRegression(nn.Module):
    def __init__(self, num_inputs):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(num_inputs, 1)

    def forward(self, x):
        yhat = torch.sigmoid(self.linear(x))
        return yhat

x = torch.tensor([[1.0]])
X = torch.tensor([[-100], [0], [100.0]])
print('x = ', x)
print('X = ', X)

model = LogisticRegression(1)

print("list(model.parameters()):\n ", list(model.parameters()))
print("\nmodel.state_dict():\n ", model.state_dict())

yhat = model(x)
print("The prediction: ", yhat)

yhat = model(X)
print("The prediction result: \n", yhat)

model = LogisticRegression(2)

x = torch.tensor([[1.0, 2.0]])
X = torch.tensor([[100, -100], [0.0, 0.0], [-100, 100]])
print('x = ', x)
print('X = ', X)


yhat = model(x)
print("The prediction result: \n", yhat)


yhat = model(X)
print("The prediction result: \n", yhat)

X = torch.tensor([-10.0])

my_model = nn.Sequential(nn.Linear(1,1), nn.Sigmoid())

yhat = my_model(X)
print("The prediction result: \n", yhat)
