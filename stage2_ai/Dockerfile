# ==========================================
# 第一阶段：编译阶段 (Builder)
# ==========================================
FROM nvcr.io/nvidia/tensorrt:24.12-py3 AS builder

RUN apt-get update && apt-get install -y \
    build-essential cmake git \
    libopencv-dev libspdlog-dev libyaml-cpp-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# 编译 C++ 工程
RUN mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc)

# ==========================================
# 第二阶段：运行阶段 (Runtime)
# ==========================================
FROM nvcr.io/nvidia/tensorrt:24.12-py3

RUN apt-get update && apt-get install -y \
    libopencv-dev \
    libspdlog-dev \
    libyaml-cpp-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 拷贝编译产物、配置、图片、以及仅包含 onnx 的 models 文件夹
COPY --from=builder /app/build/trt_demo .
COPY --from=builder /app/config.yaml .
COPY --from=builder /app/assets ./assets
COPY --from=builder /app/models/yolov8n.onnx ./models/
COPY run.sh .

# 赋予启动脚本执行权限
RUN chmod +x run.sh

# 启动脚本
CMD ["./run.sh"]