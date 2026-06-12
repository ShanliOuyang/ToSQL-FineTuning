#!/bin/bash

# 描述: 运行 Q1(3)-FineTuning.py 脚本，用于 Qwen2.5-0.5B-Instruct 模型的微调
# 作者: [邓光]
# 日期: [2025.5.29]

# 设置脚本的退出状态为最后一个命令的退出状态
set -e

# 定义 Python 脚本路径
PYTHON_SCRIPT="Q1_FineTuning.py"
EVAL_SCRIPT="Q1_evaluate.py"

# 检查 Python 脚本是否存在
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: Python 脚本 '$PYTHON_SCRIPT' 未找到。请确保脚本位于当前目录。"
    exit 1
fi

# 运行 Python 脚本
echo "正在运行 Q1_FineTuning.py 脚本..."
python "$PYTHON_SCRIPT"

# 检查脚本是否成功执行
if [ $? -eq 0 ]; then
    echo "脚本执行成功！"
else
    echo "错误: 脚本执行失败。请检查日志以获取更多信息。"
    exit 1
fi

# 运行评估脚本
echo "正在运行 Q1_evaluate.py 脚本..."
python "$EVAL_SCRIPT"
# 检查评估脚本是否成功执行
if [ $? -eq 0 ]; then
    echo "评估脚本执行成功！"
else
    echo "错误: 评估脚本执行失败。请检查日志以获取更多信息。"
    exit 1
fi
echo "所有脚本执行完成！"