import os
import numpy as np
import evaluate
import re
from datasets import Dataset
from transformers import (
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
)

import ray.train.huggingface.transformers
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

def train_func():
    # 加载train数据
    import json
    ##这里需要改成同文件夹下面的train_messages.json文件
    with open("/data/lab/Project2/train_messages.json", "r") as f:
        train_data = json.load(f)  # 假设文件包含JSON数据

    # 将对话数据转换为问答对"自然语言问题\tSQL查询"
    train_dataset_data = []
    for conversation in train_data:
        # 假设每个对话包含用户问题和助手回答
        user_messages = [msg['content'] for msg in conversation if msg['role'] == 'user']
        assistant_messages = [msg['content'] for msg in conversation if msg['role'] == 'assistant']
        # 确保有匹配的问答对
        for user_msg, assistant_msg in zip(user_messages, assistant_messages):
            train_dataset_data.append({"text": f"{user_msg}\t{assistant_msg}"})
    train_dataset = Dataset.from_list(train_dataset_data)
    
    # 加载本地tokenizer（这个是原始模型，没有下载在这个包中）
    local_model_path = "/data/lab/Project2/Qwen2.5-0.5B-Instruct"  
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    tokenizer.pad_token = tokenizer.eos_token  # 确保有pad_token

    # 添加Text-to-SQL指令模板
    def tokenize_function(examples):
    # 假设每行数据的格式是 "自然语言问题\tSQL查询"
        questions = []
        sql_queries = []
        for text in examples["text"]:
            if "\t" in text:
                parts = text.split("\t", 1)
                questions.append(parts[0].strip())
                sql_queries.append(parts[1].strip())
            else:
                # 如果没有分隔符，可能是格式问题，记录一下
                questions.append(text.strip())
                sql_queries.append("SELECT * FROM table")  # 默认值
        # 创建指令格式输入
        prompt_template = "[INST] 将以下自然语言问题转换为SQL查询：{question} [/INST]"
        prompts = [prompt_template.format(question=q) for q in questions]
        # 完整回答格式（包含输出）
        full_texts = [f"{prompt}\n{sql}" for prompt, sql in zip(prompts, sql_queries)]
        # 编码输入
        tokenized_inputs = tokenizer(full_texts, padding="max_length", truncation=True, max_length=512)
        # 创建标签 - 复制输入ID作为标签（用于因果语言模型训练）
        tokenized_inputs["labels"] = tokenized_inputs["input_ids"].copy()
        return tokenized_inputs
    
    train_dataset = train_dataset.map(tokenize_function, batched=True)

    # 加载模型（CPU优化）
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )


    # 训练参数（CPU优化）
    training_args = TrainingArguments(
        ##（这个出来的内容没有上传，因为占用内存过大）
        output_dir="ray_result/Qwen2.5_Trainer",
        save_strategy="epoch",
        per_device_train_batch_size=1,  
        gradient_accumulation_steps=4,  # 梯度累积
        learning_rate=0.0005, # 学习率设置
        num_train_epochs=6, # 这里是一共训练6个epoch
        weight_decay=0.01,
        fp16=False,  
        logging_steps=50,
        save_total_limit=4,  # 最多保存4个检查点
        report_to="none",
        ##添加内存优化
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
    )

    # 初始化Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    
    # 集成Ray Train
    callback = ray.train.huggingface.transformers.RayTrainReportCallback()
    trainer.add_callback(callback)
    trainer = ray.train.huggingface.transformers.prepare_trainer(trainer)

    # 开始训练
    trainer.train()

    # 保存最终模型到指定目录（确保路径可访问）
    final_output_dir = "final_model"
    if ray.train.get_context().get_world_rank() == 0:  # 只在主进程保存
        if not os.path.exists(final_output_dir):
            os.makedirs(final_output_dir, exist_ok=True)
        
        # 保存模型配置
        model.config.model_type = "qwen2" 
        model.config.architectures = ["Qwen2ForCausalLM"]
        model.save_pretrained(final_output_dir, safe_serialization=True,max_shard_size="500MB" )
        tokenizer.save_pretrained(final_output_dir)
        
        # 验证配置文件
        import json
        config_path = os.path.join(final_output_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
            if "model_type" not in config:
                config["model_type"] = "qwen2"
                with open(config_path, "w") as f:
                    json.dump(config, f)

    # 返回保存路径（供主程序使用）
    return final_output_dir

# 初始化Ray并启动训练(这里设置cpu数量)
ray.init(num_cpus=8, ignore_reinit_error=True)

ray_trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(num_workers=4, use_gpu=False), ##Ray的worker数量在这里
    run_config=ray.train.RunConfig(
        checkpoint_config=ray.train.CheckpointConfig(
            num_to_keep=3,
        ),
        failure_config=ray.train.FailureConfig(max_failures=2)  # 允许失败重试
    ) 
)
result = ray_trainer.fit()

# 获取保存的模型路径
if hasattr(result, 'checkpoint') and result.checkpoint:
    checkpoint_dir = result.checkpoint.to_directory()
else:
    # 如果Ray Train没有提供checkpoint，使用train_func返回的路径
    final_model_path = "final_model"  # 假设train_func返回了该路径
    if os.path.exists(final_model_path):
        checkpoint_dir = final_model_path
    else:
        raise FileNotFoundError("模型未保存在预期路径，请检查训练过程。")

# 加载最佳模型（设置检查点可看到是否出现问题）
try:
    model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    print(f"模型已成功加载自 {checkpoint_dir}")
except Exception as e:
    print(f"加载模型时出错: {e}")
    # 尝试从Ray的检查点加载
    if hasattr(result, 'checkpoint') and result.checkpoint:
        checkpoint_dir = result.checkpoint.to_directory()
        try:
            model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
            print(f"模型已成功从Ray检查点加载自 {checkpoint_dir}")
        except Exception as e:
            print(f"从Ray检查点加载模型时出错: {e}")
    else:
        print("无法加载模型，请检查保存路径和文件完整性。")