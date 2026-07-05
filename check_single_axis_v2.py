# -*- coding: utf-8 -*-
"""
统计Qwen3-VL/Qwen3.5在ScreenSpot-Pro测试集上失败样本的行列分类占比。

目的：论证"单轴锚定失败"(行对列错/列对行错)这个现象普遍存在，
用的是held-out测试集，结果直接支撑论文motivation部分。

数据来源：screenspot_eval_unified.py跑出的detail json(pred/correct字段已经是
coord_utils.py修复后的干净结果，不需要再做任何坐标修复)。

用法：
    python check_single_axis_v2.py \
        --qwen3vl_detail results_v2/screenspot_pro_detail_qwen3vl_20260629_233044.json \
        --qwen3_5_detail results_v2/screenspot_pro_detail_qwen3_5_20260630_000553.json
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument('--qwen3vl_detail', type=str, required=True)
parser.add_argument('--qwen3_5_detail', type=str, required=True)
parser.add_argument('--output_path', type=str,
                     default='analysis_results/single_axis_anchoring_v2.json')
args = parser.parse_args()


def classify_axis_failure(pred, bbox):
    """pred/bbox都已经是归一化到[0,1]的坐标（来自coord_utils.parse_point的干净结果）"""
    if pred is None:
        return "parse_fail"
    px, py = pred
    x1, y1, x2, y2 = bbox
    x_ok = x1 <= px <= x2
    y_ok = y1 <= py <= y2
    if x_ok and y_ok:
        return "both_correct"
    if y_ok and not x_ok:
        return "row_correct_col_wrong"
    if x_ok and not y_ok:
        return "col_correct_row_wrong"
    return "both_wrong"


def analyze_single_model(detail_data, model_name):
    stats = defaultdict(int)
    by_type = defaultdict(lambda: defaultdict(int))

    total = len(detail_data)
    n_fail = 0

    for item in detail_data:
        if item.get("correct"):
            continue
        n_fail += 1

        cat = classify_axis_failure(item.get("pred"), item["bbox"])
        stats[cat] += 1

        ui_type = item.get("ui_type", "unknown")
        elem_type_norm = "icon" if "icon" in str(ui_type).lower() else (
            "text" if "text" in str(ui_type).lower() else "unknown"
        )
        by_type[elem_type_norm][cat] += 1

    print(f"\n=== {model_name} ===")
    print(f"总样本: {total} | 失败样本: {n_fail} | 准确率: {(total - n_fail) / total:.2%}")

    if n_fail == 0:
        return {"model": model_name, "total": total, "n_fail": 0}

    print("失败样本分类占比：")
    category_ratio = {}
    for cat in ["row_correct_col_wrong", "col_correct_row_wrong", "both_wrong", "parse_fail"]:
        count = stats.get(cat, 0)
        ratio = count / n_fail
        category_ratio[cat] = ratio
        print(f"  {cat}: {count} ({ratio:.1%})")

    single_axis_ratio = category_ratio.get("row_correct_col_wrong", 0) + category_ratio.get(
        "col_correct_row_wrong", 0
    )
    print(f"  >> 单轴锚定合计占比: {single_axis_ratio:.1%}")

    print("\n按元素类型拆分：")
    by_type_summary = {}
    for elem_type, cat_counts in by_type.items():
        type_total = sum(cat_counts.values())
        single_axis_count = cat_counts.get("row_correct_col_wrong", 0) + cat_counts.get(
            "col_correct_row_wrong", 0
        )
        single_axis_type_ratio = single_axis_count / type_total if type_total else 0
        print(f"  {elem_type}: 失败数={type_total}, 单轴锚定占比={single_axis_type_ratio:.1%}")
        by_type_summary[elem_type] = {
            "total_failures": type_total,
            "category_counts": dict(cat_counts),
            "single_axis_anchoring_ratio": single_axis_type_ratio,
        }

    single_axis_total = stats.get("row_correct_col_wrong", 0) + stats.get("col_correct_row_wrong", 0)
    single_axis_icon = by_type.get("icon", {}).get("row_correct_col_wrong", 0) + by_type.get("icon", {}).get(
        "col_correct_row_wrong", 0
    )
    icon_share = single_axis_icon / single_axis_total if single_axis_total else None
    if icon_share is not None:
        print(f"\n  >> 单轴锚定失败中icon类型占比: {icon_share:.1%}")

    return {
        "model": model_name,
        "total": total,
        "n_fail": n_fail,
        "category_counts": dict(stats),
        "category_ratio": category_ratio,
        "single_axis_anchoring_ratio": single_axis_ratio,
        "icon_share_of_single_axis_failures": icon_share,
        "by_type": by_type_summary,
    }


def main():
    paths = {"qwen3vl": args.qwen3vl_detail, "qwen3_5": args.qwen3_5_detail}
    all_results = {}

    for model_name, path in paths.items():
        p = Path(path)
        if not p.exists():
            print(f"跳过 {model_name}：找不到文件 {path}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            detail_data = json.load(f)
        result = analyze_single_model(detail_data, model_name)
        all_results[model_name] = result

    if len(all_results) == 2:
        print("\n\n========== Qwen3-VL vs Qwen3.5 横向对比 ==========")
        print(f"{'模型':<12}{'失败数':<10}{'单轴锚定占比':<15}{'icon占比(单轴锚定中)':<20}")
        for model_name, r in all_results.items():
            ratio = r.get("single_axis_anchoring_ratio")
            icon_share = r.get("icon_share_of_single_axis_failures")
            ratio_str = f"{ratio:.1%}" if ratio is not None else "N/A"
            icon_str = f"{icon_share:.1%}" if icon_share is not None else "N/A"
            print(f"{model_name:<12}{r['n_fail']:<10}{ratio_str:<15}{icon_str:<20}")

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果已保存到 {args.output_path}")


if __name__ == "__main__":
    main()