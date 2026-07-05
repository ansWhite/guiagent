# -*- coding: utf-8 -*-
"""
比较两次独立运行 screenspot_eval_unified.py (或其改了prompt的副本)产出的detail json，
按 (img, instruction) 做逐条匹配，算出完整的混淆矩阵：

    baseline正确 + 新prompt正确 -> 仍然正确
    baseline正确 + 新prompt错误 -> 被新prompt带偏
    baseline错误 + 新prompt正确 -> 被新prompt修正
    baseline错误 + 新prompt错误 -> 仍然错误

用法：
    python compare_two_prompt_runs.py \
        --baseline_path results_v2/screenspot_pro_detail_qwen3vl_20260629_233044.json \
        --new_prompt_path pro_results/screenspot_pro_detail_qwen3vl_<时间戳>_prompt.json \
        --label "推理链prompt"

    python compare_two_prompt_runs.py \
        --baseline_path results_v2/screenspot_pro_detail_qwen3_5_20260630_000553.json \
        --new_prompt_path results_v2/screenspot_pro_detail_qwen3_5_20260701_224340_prompt.json \
        --label "推理链prompt"
"""

import json
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--baseline_path', type=str, required=True)
parser.add_argument('--new_prompt_path', type=str, required=True)
parser.add_argument('--label', type=str, default='新prompt', help='对照组的名称，仅用于打印展示')
parser.add_argument('--output_path', type=str, default='analysis_results/compare_two_prompt_runs.json')
args = parser.parse_args()


def classify_axis_failure(pred, gt_bbox):
    if pred is None:
        return "parse_fail"
    px, py = pred
    x1, y1, x2, y2 = gt_bbox
    x_ok = x1 <= px <= x2
    y_ok = y1 <= py <= y2
    if x_ok and y_ok:
        return "both_correct"
    if y_ok and not x_ok:
        return "row_correct_col_wrong"
    if x_ok and not y_ok:
        return "col_correct_row_wrong"
    return "both_wrong"


def main():
    with open(args.baseline_path, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)
    with open(args.new_prompt_path, "r", encoding="utf-8") as f:
        new_data = json.load(f)

    print(f"baseline样本数: {len(baseline_data)}")
    print(f"{args.label}样本数: {len(new_data)}")

    baseline_map = {(item["img"], item["instruction"]): item for item in baseline_data}
    new_map = {(item["img"], item["instruction"]): item for item in new_data}

    common_keys = set(baseline_map.keys()) & set(new_map.keys())
    only_in_baseline = set(baseline_map.keys()) - set(new_map.keys())
    only_in_new = set(new_map.keys()) - set(baseline_map.keys())

    print(f"\n匹配上的样本数: {len(common_keys)}")
    if only_in_baseline:
        print(f"警告：仅baseline里有、新结果里找不到的样本数: {len(only_in_baseline)}"
              f"（说明两次跑的不是完全同一批数据，需要检查是否用了同样的--data_root/--max_samples）")
    if only_in_new:
        print(f"警告：仅新结果里有、baseline里找不到的样本数: {len(only_in_new)}")

    if not common_keys:
        print("\n没有任何样本能匹配上，无法继续对比，请检查两份文件是否真的来自同一批ScreenSpot-Pro数据")
        return

    results = []
    for key in common_keys:
        b_item = baseline_map[key]
        n_item = new_map[key]

        baseline_correct = bool(b_item.get("correct"))
        new_correct = bool(n_item.get("correct"))

        if baseline_correct and new_correct:
            transition = "stayed_correct"
        elif baseline_correct and not new_correct:
            transition = "broken_by_new_prompt"
        elif not baseline_correct and new_correct:
            transition = "fixed_by_new_prompt"
        else:
            transition = "stayed_wrong"

        axis_failure_type = None
        if not baseline_correct:
            axis_failure_type = classify_axis_failure(b_item.get("pred"), b_item["bbox"])

        results.append({
            "img": key[0],
            "instruction": key[1],
            "bbox": b_item["bbox"],
            "ui_type": b_item.get("ui_type", "unknown"),
            "baseline_pred": b_item.get("pred"),
            "baseline_correct": baseline_correct,
            "axis_failure_type": axis_failure_type,
            "new_prompt_pred": n_item.get("pred"),
            "new_prompt_correct": new_correct,
            "new_prompt_response": n_item.get("response"),
            "transition": transition,
        })

    total = len(results)
    n_stayed_correct = sum(1 for r in results if r["transition"] == "stayed_correct")
    n_broken = sum(1 for r in results if r["transition"] == "broken_by_new_prompt")
    n_fixed = sum(1 for r in results if r["transition"] == "fixed_by_new_prompt")
    n_stayed_wrong = sum(1 for r in results if r["transition"] == "stayed_wrong")

    n_baseline_correct = sum(1 for r in results if r["baseline_correct"])
    n_baseline_wrong = total - n_baseline_correct
    n_new_correct = n_stayed_correct + n_fixed

    print(f"\n{'='*60}")
    print(f"汇总（对照组: {args.label}，共{total}条匹配样本）")
    print(f"{'='*60}")
    print(f"baseline准确率:     {n_baseline_correct}/{total} = {n_baseline_correct/total:.1%}")
    print(f"{args.label}准确率: {n_new_correct}/{total} = {n_new_correct/total:.1%}")
    print(f"净变化:             {(n_new_correct-n_baseline_correct)/total:+.1%}")
    print()
    print(f"被修正(错->对): {n_fixed}/{n_baseline_wrong} = {n_fixed/n_baseline_wrong:.1%}" if n_baseline_wrong else "无baseline错误样本")
    print(f"被带偏(对->错): {n_broken}/{n_baseline_correct} = {n_broken/n_baseline_correct:.1%}" if n_baseline_correct else "无baseline正确样本")
    print(f"始终正确: {n_stayed_correct}  始终错误: {n_stayed_wrong}")

    print(f"\n按失败类型细分(仅baseline错误样本):")
    by_type = {}
    for r in results:
        if r["baseline_correct"]:
            continue
        t = r["axis_failure_type"]
        by_type.setdefault(t, {"total": 0, "fixed": 0})
        by_type[t]["total"] += 1
        by_type[t]["fixed"] += int(r["transition"] == "fixed_by_new_prompt")
    for t, stat in by_type.items():
        rate = stat["fixed"] / stat["total"] if stat["total"] else 0
        print(f"  {t}: n={stat['total']}  被修正={stat['fixed']} ({rate:.1%})")

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果已保存到 {args.output_path}")


if __name__ == "__main__":
    main()