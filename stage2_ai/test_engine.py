import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import cv2
import time

# 1. 初始化 TensorRT
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)

# 2. 加载 Engine 文件
with open("models/yolov8n_fp16.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()

# 3. 分配显存（复用之前的逻辑，这里简化处理）
# 输入是 1x3x640x640 float32
input_shape = (1, 3, 640, 640)
input_size = np.prod(input_shape) * np.float32().itemsize
output_shape = (1, 84, 8400)
output_size = np.prod(output_shape) * np.float32().itemsize

d_input = cuda.mem_alloc(input_size)
d_output = cuda.mem_alloc(output_size)
stream = cuda.Stream()

# 4. 预处理图像
img = cv2.imread("assets/bus.jpg")
img_resized = cv2.resize(img, (640, 640))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
img_norm = img_rgb.astype(np.float32) / 255.0
img_chw = np.transpose(img_norm, (2, 0, 1)) # HWC -> CHW
img_input = np.expand_dims(img_chw, axis=0).copy()

# 5. 将数据拷入显存，并执行推理
cuda.memcpy_htod_async(d_input, img_input, stream)
context.execute_async_v3(stream.handle)
h_output = np.empty(output_shape, dtype=np.float32)
cuda.memcpy_dtoh_async(h_output, d_output, stream)
stream.synchronize()

print("✅ Python 推理成功！输出形状:", h_output.shape)
print("输出前 5 个框的中心点:", h_output[0, 0:2, 0:5])