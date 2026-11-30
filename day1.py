import decimal

# 弱类型语言直接声明
a = 1
b = "x"
# 变量的类型在运行时动态决定的
a = "hello"

# 字符串拼接
c = f"{"py"}{"thon"}"

# 列表
lst = [a,b,c]
print("lst:",lst)

# 字典
d = {"a": a, "b": b, "c": c}
print("d:",d)

# 空值 判断使用is None
e = None
print(e is None)

# 布尔 首字母大写
f = True
f = False

# 代码块，缩进4空格
if f == False:
    if a == "hello":
        print("hello python")

# 包管理pip/uv

# 脚本入口
# 只有执行本文件时，才会执行里面的代码，而上面的代码，只要别的文件import本文件了，就会执行上面的代码
if __name__ == "__main__":
    print("hello python!!!")

import sys
print("Python", sys.version.split()[0])

# float双精度
a = 1.23
# 除法
print(1 / 3)
# 整除
print(1 // 3)
# 幂
print(2 ** 10)
# True是1
print(True + 1)
# 保留小数点后两位
print(f"{3.1415:.2f}")

# 大写
print("abc".upper())
# 去首尾空格
print(" a b ".strip())
# 字符串转集合
print("a,b,c".split(","))
# 集合转字符串
print("-".join(['a','b']))
# 下标
print(['a','b','c'][0])
print("abc"[0])

# 字符串不可变
str = "abc"
# str[0] = 'a' 这里会报错TypeError

# list 有序 可变集合
l = [1,2,3]
l.append(4)
print(len(l))
# tuple 有序 不可变集合 当元素类型都是不可变的时候可作为字典的key
# 注意到tuple是浅层的不可变，若里面有可变元素，依旧可以修改里面的可变元素
t = (1,2,3)
# set 无序 不可重复集合
s = {1,2,3}
# dict 字典 键值对 key要求是可哈希
d = {"a":1,"b":2,"c":3}
for k,v in d.items():
    print(k,v)

# 不可变 int float str tuple bool None
# 可变 list set dict 可变对象不可哈希

# a和b指向了同一个列表
a = [1,2]
b = a
b.append(3)
print(a)

# 浅拷贝
c = a.copy()
# 切片语法[start:end:step] 左闭右开
c = a[:]
c = a[::-1] # 反转列表
# 深拷贝
import copy
d = copy.deepcopy(a)

# 5个坑点
# 1、可变默认参数
def add(item, list1 = []): # 默认值只在函数创建时赋值一次
    list1.append(item)
    return list1

add(1) # [1]
add(2) # [1,2]

# 正确写法
def add(item, list2 = None):
    if list2 is None :
        list2 = []
    list2.append(item)
    return list2

# 2、is 和 ==
a = [1,2]
b = [1,2]
print(a == b) # True
print(a is b) # False
# 如果a、b是不可变类型，那么a==b时a is b

# 判断None用is
c = None
if c is None :
    print("NULL")

# 3、遍历时删除元素
nums = [1,2,3,2,2]
for n in nums:
    if n == 2:
        nums.remove(n)
print(nums) # 会删不干净 remove删的是第一个等于n的元素
# 应该重建集合
newnums = [n for n in nums if n != 2]
print(newnums)

# 整数除法和浮点精度
print(3 / 2) #1.5
print(3 // 2) #1
print(-3 // 2) #-2 这里注意向下取整，是-2而非-1
print(0.1+0.2) #一样的二进制存储导致的精度问题 0.30000000000000004
print(round(0.1+0.2,2)) #0.3
# 金额不要用float 用decimal.Decimal
money = decimal.Decimal("0.1").__add__(decimal.Decimal("0.2"))
print(money) #0.3

# 5、缩进就是语法
# 混用tab和空格也会报错，统一用四个空格

# 6、空值判断
bool([])      # False  空列表
bool("")      # False  空字符串
bool("0")     # True   非空字符串，内容是不是 0 无所谓
bool(" ")     # True   空格也是字符
bool(0)       # False  数字零
bool(None)    # False