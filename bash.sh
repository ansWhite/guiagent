# ScreenSpot-Pro
python screenspot_eval_unified.py --benchmark screenspot_pro \
    --model_type qwen3vl --model_path "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct" \
    --data_root "/home/lenovo/cyx/data/ScreenSpot-Pro" --gpu 0



# ScreenSpot-Pro
python screenspot_eval_unified.py --benchmark screenspot_pro \
    --model_type qwen3_5 --model_path "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"  \
    --data_root "/home/lenovo/cyx/data/ScreenSpot-Pro" --gpu 1

# ScreenSpot-Pro
python screenspot_eval_unified_prompt.py --benchmark screenspot_pro \
    --model_type qwen3vl --model_path "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct" \
    --data_root "/home/lenovo/cyx/data/ScreenSpot-Pro" --gpu 0


# ScreenSpot-Pro
python screenspot_eval_unified_prompt.py --benchmark screenspot_pro \
    --model_type qwen3_5 --model_path "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"  \
    --data_root "/home/lenovo/cyx/data/ScreenSpot-Pro" --gpu 1


# 对于pro原来错误的样本，用推理链修正后，再评估一次
python spatial_reasoning_self_correct.py --model_type qwen3vl
python spatial_reasoning_self_correct.py --model_type qwen3_5

# 对于全量pro数据，评估一次推理链修正后的结果
python reasoning_regression_check.py --model_type qwen3vl --n_samples -1
python reasoning_regression_check.py --model_type qwen3_5 --n_samples -1