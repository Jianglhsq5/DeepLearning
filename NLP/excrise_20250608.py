from __future__ import print_function
import torch

# 初始化空矩阵
x = torch.empty(5, 3)
print(x)
# 初始化随机矩阵
y = torch.rand(5, 3)
print(y)
# 初始化一个零矩阵,并声明数据类型
z = torch.zeros(5, 3, dtype=torch.long)
print(z)
# 创建默认值张量
a = torch.tensor([2.5 ,1.5])
print(a)
# 利用new_methods方法得到一个张量
b = x.new_ones(5, 3, dtype=torch.double)
print(b)
# 利用randn_like得到一个张量
c = torch.randn_like(x, dtype=torch.float)
print(c)
# 获取张量大小
print(c.size())