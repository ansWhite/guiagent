import sglang as sgl

# 尝试加载一个较小的模型，例如 Qwen3.5-9B
# 如果成功，说明环境基本没问题
model_name = "Qwen/Qwen3.5-9B"
print(f"Attempting to load {model_name}...")
try:
    # 初始化一个简单的推理引擎
    # 注意：这只是一个加载测试，并不是完整的服务启动
    runtime = sgl.Runtime(model_path=model_name)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Failed to load model: {e}")