"""
统一评测脚本 (v2) —— 同时支持 ScreenSpot / ScreenSpot-V2 / ScreenSpot-Pro 三种benchmark，
以及 OS-Atlas / UI-TARS / Qwen3-VL / Qwen3.5-VL 四种模型。

[v2核心变更]
1. 坐标解析统一从 coord_utils.py 导入，不再每个脚本各自维护一份
   (v1版本的bug：parse_point整体判断"x>1 or y>1"导致混合格式被错误缩放，
    在 screenspot_pro_eval.py 和 screenspot_eval_qwen3vl.py 两个独立副本里都验证存在过)
2. 三种benchmark的数据加载逻辑统一抽象成 load_xxx() 函数，返回统一的内部样本格式，
   后续推理/评测主流程完全benchmark无关，不用再为每个benchmark写一份重复的主循环。

用法：
    # ScreenSpot v1
    python screenspot_eval_unified.py --benchmark screenspot \
        --model_type qwen3vl --model_path /path/to/model \
        --screenspot_imgs /path/to/screenspot_imgs \
        --screenspot_test /path/to/screenspot_data --task all

    # ScreenSpot v2 (复用同一套图片，json后缀不同)
    python screenspot_eval_unified.py --benchmark screenspot_v2 \
        --model_type qwen3_5 --model_path /path/to/model \
        --screenspot_imgs /path/to/screenspot_imgs \
        --screenspot_test /path/to/screenspot_data --task all

    # ScreenSpot-Pro
    python screenspot_eval_unified.py --benchmark screenspot_pro \
        --model_type qwen3vl --model_path /path/to/model \
        --data_root /path/to/ScreenSpot-Pro
数据
"/home/lenovo/cyx/data/ScreenSpot-Pro"

"/home/lenovo/.cache/huggingface/hub/datasets--OS-Copilot--ScreenSpot-v2/snapshots/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"
"/home/lenovo/.cache/huggingface/hub/datasets--OS-Copilot--ScreenSpot-v2/snapshots/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c/screenspotv2_imgs/screenspotv2_image"

模型
"/home/lenovo/.cache/huggingface/hub/models--ByteDance-Seed--UI-TARS-1.5-7B/snapshots/683d002dd99d8f95104d31e70391a39348857f4e/"
"/home/lenovo/.cache/huggingface/hub/models--OS-Copilot--OS-Atlas-Base-7B/snapshots/7ed87a4f5904cb3cd0c7ce673ea62656256e7b07"
"/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"
"/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct"
"""

import json
import os
import argparse
import datetime
import logging
from glob import glob
from tqdm import tqdm
 
import torch
from PIL import Image
 
from coord_utils import parse_point, is_correct  # v2: 统一坐标解析
 
# ---------- 参数 ----------
parser = argparse.ArgumentParser()
parser.add_argument('--benchmark', type=str, required=True,
                     choices=['screenspot', 'screenspot_v2', 'screenspot_pro'])
parser.add_argument('--model_type', type=str, required=True,
                     choices=['osatlas', 'uitars', 'qwen3vl', 'qwen3_5'])
parser.add_argument('--model_path', type=str, required=True)
parser.add_argument('--output_dir', type=str, default='./results_v2')
parser.add_argument('--max_new_tokens', type=int, default=128)
parser.add_argument('--max_samples', type=int, default=-1,
                     help='每个task/app最多测多少条，-1表示全部')
parser.add_argument('--gpu', type=int, default=0,
                     help='指定使用哪张GPU卡(默认0)，避免device_map=auto在多卡环境下行为不确定')
 
# screenspot / screenspot_v2 专用参数
parser.add_argument('--screenspot_imgs', type=str, default=None)
parser.add_argument('--screenspot_test', type=str, default=None)
parser.add_argument('--task', type=str, default='all',
                     choices=['mobile', 'desktop', 'web', 'all'])
 
# screenspot_pro 专用参数
parser.add_argument('--data_root', type=str, default=None,
                     help='ScreenSpot-Pro根目录，下面应有images/和annotations/')
 
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
 
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
 
if args.benchmark in ('screenspot', 'screenspot_v2'):
    if not args.screenspot_imgs or not args.screenspot_test:
        raise ValueError("screenspot/screenspot_v2 需要 --screenspot_imgs 和 --screenspot_test")
elif args.benchmark == 'screenspot_pro':
    if not args.data_root:
        raise ValueError("screenspot_pro 需要 --data_root")
 
 
# ------------------------------------------------------------------ #
# 数据加载：三种benchmark分别实现，统一输出内部样本格式
# ------------------------------------------------------------------ #
def load_screenspot_v1_v2(json_suffix):
    """
    返回统一格式样本列表，每条包含：
        img_path, instruction, bbox_xywh(原始像素[x,y,w,h]), ui_type, task, source
    bbox暂不归一化，等拿到图片真实宽高后再统一处理。
    """
    tasks = ["mobile", "desktop", "web"] if args.task == "all" else [args.task]
    samples = []
    for task in tasks:
        json_path = os.path.join(args.screenspot_test, f"screenspot_{task}{json_suffix}.json")
        data = json.load(open(json_path, 'r'))
        if args.max_samples > 0:
            data = data[:args.max_samples]
        for item in data:
            samples.append({
                "img_path": os.path.join(args.screenspot_imgs, item["img_filename"]),
                "img_filename": item["img_filename"],
                "instruction": item["instruction"],
                "bbox_xywh": item["bbox"],  # [x, y, w, h]
                "ui_type": item["data_type"],  # v1/v2字段名是data_type
                "task": task,
                "source": item.get("data_source", ""),
            })
    return samples
 
 
def load_screenspot_pro():
    """
    返回统一格式样本列表，每条包含：
        img_path, instruction, bbox_x1y1x2y2(原始像素), img_size(若标注里有), ui_type, task(=app_name)
    """
    annotation_files = sorted(glob(os.path.join(args.data_root, 'annotations', '*.json')))
    samples = []
    for ann_path in annotation_files:
        app_name = os.path.basename(ann_path).replace('.json', '')
        data = json.load(open(ann_path, 'r'))
        if args.max_samples > 0:
            data = data[:args.max_samples]
        for item in data:
            samples.append({
                "img_path": os.path.join(args.data_root, 'images', item['img_filename']),
                "img_filename": item['img_filename'],
                "instruction": item["instruction"],
                "bbox_x1y1x2y2": item["bbox"],  # [x1, y1, x2, y2]
                "img_size": item.get("img_size"),  # 可能直接给了(W,H)，没有则用PIL读取
                "ui_type": item.get("ui_type", "unknown"),  # Pro字段名是ui_type
                "task": app_name,
                "platform": item.get("platform", ""),
                "group": item.get("group", ""),
                "source": item.get("application", app_name),
            })
    return samples
 
 
def normalize_bbox(sample, W, H):
    """把不同格式的原始bbox统一归一化成[x1,y1,x2,y2](0-1范围)"""
    if "bbox_xywh" in sample:
        x, y, w, h = sample["bbox_xywh"]
        return [x / W, y / H, (x + w) / W, (y + h) / H]
    elif "bbox_x1y1x2y2" in sample:
        x1, y1, x2, y2 = sample["bbox_x1y1x2y2"]
        return [x1 / W, y1 / H, x2 / W, y2 / H]
    raise ValueError(f"样本里没有可识别的bbox字段: {sample.keys()}")
 
 
# ------------------------------------------------------------------ #
# 模型加载（四种模型类型，复用Pro脚本已验证的逻辑）
# ------------------------------------------------------------------ #
logging.info(f"加载模型 [{args.model_type}]：{args.model_path}")
 
if args.model_type == 'osatlas':
    from transformers import Qwen2VLForConditionalGeneration as ModelClass
elif args.model_type == 'uitars':
    from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
elif args.model_type == 'qwen3vl':
    from transformers import Qwen3VLForConditionalGeneration as ModelClass
elif args.model_type == 'qwen3_5':
    # 已在多轮对话里验证可用，不要改成其他未验证过的类名
    from transformers import AutoModelForImageTextToText as ModelClass
 
from transformers import AutoProcessor
 
model = ModelClass.from_pretrained(
    args.model_path, dtype=torch.bfloat16, device_map=f"cuda:{args.gpu}"
).eval()
processor = AutoProcessor.from_pretrained(args.model_path)
logging.info("模型加载完成")
 
SPATIAL_REASONING_PROMPT_TEMPLATE = (
    'In this UI screenshot, find the element corresponding to "{instruction}".\n\n'
    'Before giving the final coordinate, reason step by step:\n'
    '1. What type of element is the target? (button / icon / text label / toggle switch / '
    'checkbox / input field / menu item / etc.)\n'
    '2. Where does this type of element typically sit within the UI layout? For example:\n'
    '   - A toggle switch is usually positioned at the right end of its row, '
    'to the right of its text label, not at the label\'s own position.\n'
    '   - Toolbar icons are arranged in a dense row/column grid; you must confirm BOTH '
    'the row and the column, not just one axis, to avoid matching a similar-looking icon '
    'in the wrong row or column.\n'
    '   - Close/minimize/settings-type buttons are usually in a corner of a window, '
    'panel, or toolbar.\n'
    '3. Are there any spatial landmarks in the image that help locate it? '
    '(adjacent text, aligned controls, the boundary of the region it belongs to)\n'
    '4. Combine the above to determine the final coordinate.\n\n'
    'Output your answer in EXACTLY this format, with no extra text:\n'
    'Reasoning: [2-3 sentences describing your reasoning]\n'
    'click(point=(<x>, <y>))\n\n'
    'where x and y are normalized coordinates in [0,1], '
    'top-left is (0,0), bottom-right is (1,1).'
)
 
 
def infer(img: Image.Image, prompt_text: str) -> str:
    if args.model_type in ('qwen3vl', 'qwen3_5'):
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt_text},
        ]}]
        if args.model_type == 'qwen3_5':
            try:
                text_input = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text_input = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        else:
            text_input = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = processor(text=[text_input], images=[img], return_tensors="pt").to(model.device)
    else:
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt_text},
        ]}]
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text_input], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt"
        ).to(model.device)
 
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    trimmed = generated_ids[0][inputs.input_ids.shape[1]:]
    return processor.batch_decode([trimmed], skip_special_tokens=True)[0]
 
 
# ------------------------------------------------------------------ #
# 主流程：benchmark无关，统一处理
# ------------------------------------------------------------------ #
if args.benchmark == 'screenspot':
    samples = load_screenspot_v1_v2(json_suffix='')
elif args.benchmark == 'screenspot_v2':
    samples = load_screenspot_v1_v2(json_suffix='_v2')
else:
    samples = load_screenspot_pro()
 
logging.info(f"[{args.benchmark}] 共加载 {len(samples)} 条样本")
 
all_results = []
by_task = {}  # task(对screenspot是mobile/desktop/web，对pro是app_name) -> {total, correct, text:[], icon:[]}
 
for sample in tqdm(samples, desc=args.benchmark):
    if not os.path.exists(sample["img_path"]):
        logging.warning(f"图片不存在: {sample['img_path']}")
        continue
 
    img = Image.open(sample["img_path"]).convert("RGB")
    if sample.get("img_size"):
        W, H = sample["img_size"]
    else:
        W, H = img.size
 
    bbox_norm = normalize_bbox(sample, W, H)
 
    prompt = SPATIAL_REASONING_PROMPT_TEMPLATE.format(instruction=sample["instruction"])
    response = infer(img, prompt)
    pred = parse_point(response, model_type=args.model_type, img_w=W, img_h=H)  # v2: 统一解析
 
    correct = is_correct(pred, bbox_norm) if pred is not None else False
 
    task = sample["task"]
    by_task.setdefault(task, {"total": 0, "correct": 0, "text": [], "icon": []})
    by_task[task]["total"] += 1
    by_task[task]["correct"] += int(correct)
    bucket = "text" if sample["ui_type"] == "text" else "icon"
    by_task[task][bucket].append(1 if correct else 0)
 
    all_results.append({
        "task": task,
        "img": sample["img_filename"],
        "instruction": sample["instruction"],
        "bbox": bbox_norm,
        "ui_type": sample["ui_type"],
        "pred": list(pred) if pred else None,
        "response": response,
        "correct": correct,
        "source": sample.get("source", ""),
        "platform": sample.get("platform", ""),
    })
 
# ------------------------------------------------------------------ #
# 汇总
# ------------------------------------------------------------------ #
task_summary = []
for task, stat in by_task.items():
    text_acc = sum(stat["text"]) / len(stat["text"]) if stat["text"] else 0
    icon_acc = sum(stat["icon"]) / len(stat["icon"]) if stat["icon"] else 0
    avg_acc = stat["correct"] / stat["total"] if stat["total"] else 0
    task_summary.append({
        "task": task, "total": stat["total"], "correct": stat["correct"],
        "avg_acc": avg_acc, "text_acc": text_acc, "icon_acc": icon_acc,
    })
    logging.info(f"[{task}] Acc: {avg_acc:.4f} ({stat['correct']}/{stat['total']})  "
                 f"Text: {text_acc:.4f}  Icon: {icon_acc:.4f}")
 
total_all = sum(s["total"] for s in task_summary)
correct_all = sum(s["correct"] for s in task_summary)
overall_acc = correct_all / total_all if total_all else 0
 
all_text = [r for r in all_results if r["ui_type"] == "text"]
all_icon = [r for r in all_results if r["ui_type"] != "text"]
text_acc_all = sum(r["correct"] for r in all_text) / len(all_text) if all_text else 0
icon_acc_all = sum(r["correct"] for r in all_icon) / len(all_icon) if all_icon else 0
 
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
summary_path = os.path.join(args.output_dir, f"{args.benchmark}_summary_{args.model_type}_{timestamp}_prompt.json")
detail_path = os.path.join(args.output_dir, f"{args.benchmark}_detail_{args.model_type}_{timestamp}_prompt.json")
 
with open(summary_path, 'w', encoding='utf-8') as f:
    json.dump({
        "benchmark": args.benchmark, "model_type": args.model_type,
        "overall_acc": overall_acc, "text_acc": text_acc_all, "icon_acc": icon_acc_all,
        "total": total_all, "correct": correct_all, "by_task": task_summary,
    }, f, ensure_ascii=False, indent=2)
 
with open(detail_path, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
 
logging.info("\n" + "=" * 60)
logging.info(f"[{args.benchmark}] 全局结果 [{args.model_type}]")
logging.info("=" * 60)
logging.info(f"总体 Acc:  {overall_acc:.4f}  ({correct_all}/{total_all})")
logging.info(f"Text Acc:  {text_acc_all:.4f}")
logging.info(f"Icon Acc:  {icon_acc_all:.4f}")
logging.info(f"\n汇总结果: {summary_path}")
logging.info(f"详细结果: {detail_path}")