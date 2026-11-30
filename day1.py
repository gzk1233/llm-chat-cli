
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

# 布尔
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