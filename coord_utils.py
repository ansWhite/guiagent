# -*- coding: utf-8 -*-
"""
共享坐标解析模块。

所有ScreenSpot系列评测脚本(v1/v2/Pro)必须从这里导入坐标解析逻辑，
不允许任何脚本自己再写一份parse_point/normalize逻辑——
这是GUI-Agent v1版本踩过的坑：Pro的parse_point被发现并修复了bug，
但v1/v2的评测脚本是独立代码副本，同样的bug很可能从未被检查过。
统一成一个模块之后，修一次就能让所有评测脚本同时受益，不会再出现"修了一个、忘了另一个"的情况。

核心bug记录(2026-06-21修复)：
原逻辑 `if x > 1 or y > 1: x, y = x/1000, y/1000` 是整体判断，
模型偶尔输出混合格式(如一个坐标带小数点、另一个不带)时，
会把本来正确的那个坐标也错误地缩放，导致Qwen3-VL/Qwen3.5在ScreenSpot-Pro上的
准确率被低估约5-6个百分点。已改为逐坐标独立判断。
"""

import re
import math


def normalize_single(v: float) -> float:
    """
    单个坐标值的归一化：>1 就当作漏了小数点的 0-1000 坐标，除以1000。
    必须逐个坐标独立调用，不要把 x,y 绑在一起做整体判断。
    """
    return v / 1000 if v > 1 else v


def parse_point(response: str, model_type: str = None, img_w: int = None, img_h: int = None):
    """
    从模型response里解析出归一化坐标点 (x, y)。

    参数:
        response: 模型原始输出文本
        model_type: 'uitars'时会尝试smart_resize还原逻辑，其余模型不需要
        img_w, img_h: 仅uitars需要，用于smart_resize还原

    返回: (x, y) 归一化坐标，解析失败返回 None
    """
    # qwen3_5系列可能有<think>标签，先剥离干扰解析
    response = strip_think(response)

    # 格式一: click(point=(x, y))
    m = re.search(r'click\(point=\(([0-9.]+),\s*([0-9.]+)\)\)', response)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        return normalize_single(x), normalize_single(y)

    # 格式二: [[x1,y1,x2,y2]] bbox格式，取中心点 (OS-Atlas等模型可能输出这种格式)
    m = re.search(r'\[\[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]\]', response)
    if m:
        x1, y1, x2, y2 = map(float, m.groups())
        x1, x2 = normalize_single(x1), normalize_single(x2)
        y1, y2 = normalize_single(y1), normalize_single(y2)
        return (x1 + x2) / 2, (y1 + y2) / 2

    # 格式三: 兜底，找最后一对括号里的数字
    matches = re.findall(r'\(([0-9.]+),\s*([0-9.]+)\)', response)
    for mx, my in reversed(matches):
        x, y = float(mx), float(my)
        if x <= 1 and y <= 1:
            return x, y
        if x > 1 or y > 1:
            if img_w and img_h and model_type == 'uitars':
                new_h, new_w = smart_resize(img_h, img_w)
                nx, ny = x / new_w, y / new_h
                if 0 <= nx <= 1 and 0 <= ny <= 1:
                    return nx, ny
            nx, ny = normalize_single(x), normalize_single(y)
            if 0 <= nx <= 1 and 0 <= ny <= 1:
                return nx, ny

    return None


_THINK_BLOCK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)


def strip_think(response: str) -> str:
    """去掉 <think>...</think> 推理块(qwen3_5等思考模型需要)，避免坐标解析被干扰"""
    cleaned = _THINK_BLOCK_RE.sub('', response)
    if '<think>' in cleaned and '</think>' not in cleaned:
        cleaned = re.sub(r'<think>.*', '', cleaned, flags=re.DOTALL)
    return cleaned.strip()


def smart_resize(height, width, factor=28, min_pixels=100 * 28 * 28, max_pixels=16384 * 28 * 28):
    """
    Qwen2.5-VL系列(UI-TARS底座)的图片预处理缩放函数。
    模型输出的绝对坐标是基于这个缩放后分辨率的，需要先按此还原。
    """
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def is_correct(pred, bbox_norm):
    """判断预测点是否落在归一化bbox内"""
    if pred is None:
        return False
    x, y = pred
    x1, y1, x2, y2 = bbox_norm
    return x1 <= x <= x2 and y1 <= y <= y2


# ---------- 自检：跑一遍已知case，确认这个模块本身没有引入新bug ----------
if __name__ == "__main__":
    test_cases = [
        ("click(point=(0.512, 641))", (0.512, 0.641)),   # 漏小数点混合格式，之前的bug case
        ("click(point=(0.505, 0.705))", (0.505, 0.705)),  # 正常归一化格式
        ("click(point=(523, 847))", (0.523, 0.847)),      # 两个都是0-1000格式
        ("[[100, 200, 300, 400]]", (0.2, 0.3)),           # bbox格式，0-1000，中心点(200,300)/1000
    ]
    print("自检测试：")
    all_pass = True
    for response, expected in test_cases:
        result = parse_point(response)
        ok = result is not None and abs(result[0] - expected[0]) < 1e-6 and abs(result[1] - expected[1]) < 1e-6
        all_pass = all_pass and ok
        print(f"  输入: {response!r}")
        print(f"  期望: {expected}  实际: {result}  {'✓' if ok else '✗ 不一致!'}")
    print(f"\n{'全部通过' if all_pass else '存在不一致，需要检查'}")