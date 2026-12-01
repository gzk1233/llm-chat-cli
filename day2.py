# 回炉
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

def count_words(text):
    """词汇频率统计"""
    text = text.lower()
    for word in ".,;'!":
        text = text.replace(word," ")
    res = dict()
    for word in text.split():
        res[word] = res.get(word,0)+1
    return res

def to_set_remain(lst):
    """列表保持有序去重"""
    return list(dict.fromkeys(lst))

def sort_by_ages(users):
    """根据age排序"""
    users.sort(key=lambda u: u["age"])
    return users

def review():
    """回炉10道"""
    # 1.统计词频
    print(count_words("a b a c"))
    # 2.列表去重保持顺序
    print(to_set_remain([3, 1, 3, 2, 1]))
    # 3.按age升序排序
    print(sort_by_ages([{"name": "a", "age": 30}, {"name": "b", "age": 20}]))
    # 4.bool("0") True bool("") False bool([]) False bool(0.0) False
    # 5.格式化
    print(f"{1234.5:,.2f}")
    # 6.安全取值
    d = {"a": 1}
    print(d.get("b", 0))
    # 7. 字符串反转
    s = "abc"
    print(s[::-1])
    # 8.判断key是否存在
    if "a" in d:
        print("yes")
    # 9.合并两个dict
    d2 = {"b": 2}
    new_dict1 = d.copy()
    new_dict1.update(d2)
    print(new_dict1)
    print(d | d2)
    print({**d, **d2})
    # 10. 列表推导
    lst = [1, 2, 3, 4, 5]
    new_lst = [n ** 2 for n in lst if n % 2 == 0]
    print(new_lst)

# 参数顺序必须是：位置 → 默认 → *args → **kwargs
# *c会把后面除了关键字以外的全部合并成一个元组
# **d处理关键字调用，key必须是字符串
def f(a,b=2,*c,**d):
    print(a,b,c,d)

# 返回值
# 没有return的函数返回None
def min_max(nums : list) -> tuple:
    """返回列表中最小值和最大值"""
    return min(nums), max(nums) # 返回一个tuple

# 类型注解
# 可以理解为指定参数类型、返回值类型，但是不影响实际运行，是为了规范，IDE会提示，mypy检查
def greet(name: str, times: int = 1) -> str:
    return f"你好，{name}！" * times

# lambda
def lmd():
    users = [{"name": "a", "age": 30}, {"name": "b", "age": 20}]
    print(sorted(users,key = lambda u: u["age"]))
    print(sorted(users,key = lambda u: -u["age"]))
    print(list(map(lambda u: u["age"], users))) # map迭代字典元素
    print(list(filter(lambda u: u["age"] > 26, users))) # 过滤

# 对象
# self即java里的this，但是需显示写在参数中，python没有自动注入
class User:
    # 类属性 当类属性是可变对象时，所有实例共享
    # 因此原则是类属性只放常量，可变的一律放在__init__中初始化
    h = [1,2]
    def __init__(self, name: str, age: int):
        # 实例属性 每个实例独立
        self.name = name
        self.age = age

    def greet(self) -> str:
        return f"我是 {self.name}，{self.age} 岁"

# 相当于java里lombok的@Data
@dataclass
class Student:
    name: str
    age: int

def study():
    """docstring 函数第一行说明用途参数返回值"""
    f(1)  # 1 2 () {}
    f(1, 3)  # 1 3 () {}
    f(1, 3, 4, 5)  # 1 3 (4, 5) {}
    f(1, 3, x=9)  # 1 3 () {'x': 9}
    f(1, 3, 4, 5, y=9)  # 1 3 (4, 5) {'y': 9}
    f(a=1, b=3)  # 关键字调用

    print(min_max([3,1,2,4,5]))
    print(greet("kk", 2))
    lmd()
    u1 = User("kk", 22)
    u1.h.append(3)
    u2 = User("jj", 23)
    print(u1.greet())
    print(u2.h)

    # logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    log = logging.getLogger(__name__)
    log.warning("warning-info")
    log.error("error-info")



    # IO流
    # 异常处理 1、捕获具体异常 2、except中记录详细错误日志 3、能处理才捕获，否则抛出，不要吞异常
    try:
        # 读
        # 指定编码encoding="utf-8"不写会乱码 with自动关闭文件
        with open("config.json", encoding="utf-8") as file:
            # 读取json转为python对象
            data = json.load(file)
            log.info("读取config.json成功: %s", data)
        # 写
        # 指定"w"写模式，文件不存在会先创建，存在的话会清空已有内容进行覆盖；默认是"r"读模式
        with open("stats.json", "w", encoding="utf-8") as file:
            # 把python对象写入文件 ensure_ascii=False 中文会直接写中文，不会转unicode indent=2格式化缩进2格
            json.dump(data, file, ensure_ascii=False, indent=2)
            log.info("写入stats.json成功")

        # pathlib 面向对象的路径管理库
        p = Path("config.json")
        print(p.exists(), p.suffix, p.stem) # 文件是否存在、文件后缀名、不加后缀的文件名
    except FileNotFoundError:
        log.error("配置文件不存在，请检查路径")
    except json.JSONDecodeError as e:
        log.error(f"JSON 格式错误：第 {e.lineno} 行 {e.msg}")
    except Exception as e:  # 兜底，但要记录
        log.error(f"未知错误：{type(e).__name__}: {e}")
    finally:
        log.info("处理结束")



if __name__ == "__main__":
    review()
    study()
    # python day2.py test.json stats.json
    if len(sys.argv) != 3:
        print("用法：python day2.py <input.json> <output.json>")
        sys.exit(1)
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    log = logging.getLogger(__name__)
    try:
        with open(input_file, "r", encoding="utf-8") as file:
            ori_data = json.load(file)
            log.info("read file data : %s", ori_data)
        data = ori_data["users"]
        total_people = len(data)
        total_age = 0
        city_people = {}
        for u in data:
            total_age += u["age"]
            city_people[u["city"]] = city_people.get(u["city"], 0) + 1
        res = {"total": total_people, "avg_age": round(total_age / max(total_people, 1), 2), "cities": city_people}
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(res, file, ensure_ascii=False, indent=2)
            log.info("write file")
    except FileNotFoundError:
        log.error("file not found")
    except json.JSONDecodeError as e:
        log.error(f"JSON error on {e.lineno} {e.msg}")
    except KeyError as e:
        log.error(f"字段缺失：{e.args[0]}")
    except Exception as e:
        log.error(f"未知错误：{type(e).__name__}: {e}")



