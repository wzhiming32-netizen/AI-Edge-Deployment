#!/bin/bash
# run.sh

# 检查容器内是否有 engine 文件
if [ ! -f "models/yolov8n_fp16.engine" ]; then
    echo "⚠️ 未找到 Engine 文件，正在容器内根据 ONNX 自动生成..."
    trtexec --onnx=models/yolov8n.onnx --saveEngine=models/yolov8n_fp16.engine --fp16
    echo "✅ Engine 生成完毕！"
fi

# 运行主程序
./trt_demo