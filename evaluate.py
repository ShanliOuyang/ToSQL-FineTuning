import os
import re
import json
import torch
import glob
import argparse
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# 评估配置
##由于检查点过多过大，因此没有保存。检查时可忽略对检查点的检查
CHECKPOINT_DIR = "/data/lab/Project2/ray_result/Qwen2.5_Trainer"
##改成本地的test_message路径
VALIDATION_FILE = "/data/lab/Project2/test_messages.json" 
##同样因为过大没有保存，这个是最初模型的路径
ORIGINAL_MODEL_PATH = "/data/lab/Project2/Qwen2.5-0.5B-Instruct"

def load_validation_data(use_full_dataset=True):
    """加载验证数据集"""
    print(f"从 {VALIDATION_FILE} 加载验证数据...")
    with open(VALIDATION_FILE, "r") as f:
        val_data = json.load(f)
    
    # 将对话数据转换为问答对
    val_dataset_data = []
    for conversation in val_data:
        user_messages = [msg['content'] for msg in conversation if msg['role'] == 'user']
        assistant_messages = [msg['content'] for msg in conversation if msg['role'] == 'assistant']
        # 确保有匹配的问答对
        for user_msg, assistant_msg in zip(user_messages, assistant_messages):
            val_dataset_data.append({"text": f"{user_msg}\t{assistant_msg}"})       
    return Dataset.from_list(val_dataset_data)

##修复配置文件
def fix_config_file(config_path):
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        return False       
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        # 检查并修复配置
        modified = False
        if config.get("model_type") != "qwen2":
            config["model_type"] = "qwen2"
            modified = True
        # 检查是否有"Qwen2ForCausalLM"架构
        if "architectures" not in config or "Qwen2ForCausalLM" not in config["architectures"]:
            config["architectures"] = ["Qwen2ForCausalLM"]
            modified = True
        # 检查是否有"trust_remote_code"设置
        if modified:
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)
            print(f"配置文件已修复: {config_path}")
        return True
    except Exception as e:
        print(f"修复配置文件出错: {e}")
        return False

def evaluate_checkpoint(checkpoint_path, val_dataset, max_samples=None):
    print(f"\n正在评估检查点: {checkpoint_path}")
    # 检查配置文件
    config_path = os.path.join(checkpoint_path, "config.json")
    fix_config_file(config_path)
    try:
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            trust_remote_code=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True
        )
        model.eval()  # 设置为评估模式
        # 尝试从检查点加载tokenizer，失败则使用原始模型的tokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                checkpoint_path,
                trust_remote_code=True
            )
        except:
            print(f"从检查点加载tokenizer失败，使用原始模型tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(
                ORIGINAL_MODEL_PATH,
                trust_remote_code=True
            )  
        #设置左侧填充
        tokenizer.padding_side = 'left'
        # 确保pad_token设置正确
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # 限制样本数量
        if max_samples and max_samples < len(val_dataset):
            val_dataset = val_dataset.select(range(max_samples))
            print(f"限制评估样本数量为: {max_samples}")
        else:
            print(f"使用全部 {len(val_dataset)} 个样本进行评估")
        # 准备输入和参考数据
        questions = []
        reference_sqls = []
        
        for example in val_dataset:
            text = example["text"]
            if "\t" in text:
                question, sql = text.split("\t", 1)
                questions.append(question.strip())
                reference_sqls.append(sql.strip())
            else:
                questions.append(text.strip())
                reference_sqls.append("SELECT * FROM table")
                
                
        # 创建提示模板并执行生成
        prompt_template = "[INST] 将以下自然语言问题转换为SQL查询：{question} [/INST]\n"
        prompts = [prompt_template.format(question=q) for q in questions]
        
        # 生成SQL查询
        generated_sqls = []
        
        print(f"正在生成SQL查询...(共{len(prompts)}个)")
        batch_size = 8  # 可调整的批量大小
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            print(f"处理批次 {i//batch_size + 1}/{(len(prompts)+batch_size-1)//batch_size}")
            
            # 编码输入
            inputs = tokenizer(batch_prompts, padding=True, return_tensors="pt", truncation=True)
            
            # 使用生成函数
            with torch.no_grad():
                outputs = model.generate(
                    inputs.input_ids,
                    max_new_tokens=128,
                    do_sample=False,  # 使用贪婪解码
                    num_beams=1,      # 简单生成
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                
            # 解码结果
            decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            
            # 修改 extract_sql 函数
            def extract_sql(text):
                # 方法1: 使用指令分隔符后的换行符
                if "[/INST]" in text and "\n" in text.split("[/INST]", 1)[1]:
                    # 提取 [/INST] 后的第一个换行符后的内容
                    return text.split("[/INST]", 1)[1].split("\n", 1)[1].strip()
                # 方法2: 只使用指令分隔符
                elif "[/INST]" in text:
                    return text.split("[/INST]", 1)[1].strip()
                # 方法3: 只查找换行符后的内容
                elif "\n" in text:
                    # 获取最后一行内容
                    return text.split("\n")[-1].strip()
                # 方法4: 查找SQL关键字
                sql_pattern = re.search(r'SELECT\s+.+', text, re.IGNORECASE)
                if sql_pattern:
                    return sql_pattern.group(0).strip()
                    
                # 默认返回原文本
                return text.strip()

            # 从生成的文本中提取SQL
            generated_sqls = [extract_sql(output) for output in decoded_outputs]            
        
        # 打印一些示例用于直观检查
        print("\n=== 生成示例 ===")
        for i in range(min(3, len(generated_sqls))):
            print(f"\n例 {i+1}:")
            print(f"问题: {questions[i]}")
            print(f"生成SQL: {generated_sqls[i]}")
            print(f"参考SQL: {reference_sqls[i]}")
            
        # 添加SQL解析器进行更严谨的语法检查
        def is_valid_sql(sql_query):
            try:
                # 使用sqlparse库解析SQL
                import sqlparse
                parsed = sqlparse.parse(sql_query)
                return len(parsed) > 0 and bool(parsed[0].tokens)
            except:
                return False
        
        # 规范化SQL后再比较，允许一定程度的差异
        def normalize_sql(sql):
            # 移除多余空格，统一大小写关键词
            sql = re.sub(r'\s+', ' ', sql).strip()
            # 将SQL关键词转为大写
            keywords = ["SELECT", "FROM", "WHERE", "GROUP BY", "HAVING", "ORDER BY", 
                    "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "ON", "AND", "OR"]
            sql_upper = sql.upper()
            for keyword in keywords:
                sql_upper = re.sub(r'\b' + keyword + r'\b', keyword, sql_upper, flags=re.IGNORECASE)
            return sql_upper
           
        # 计算评估指标
        #语法准确率（确认是否可运行）
        valid_sqls = sum(1 for sql in generated_sqls if is_valid_sql(sql))
        parser_syntax_accuracy = valid_sqls / len(generated_sqls) if generated_sqls else 0
        
        # 2. 语义准确率（完全匹配才为1）
        # 修改语义准确率计算
        exact_matches = sum(1 for gen, ref in zip(generated_sqls, reference_sqls) 
                        if normalize_sql(gen) == normalize_sql(ref))
        semantic_accuracy = exact_matches / len(generated_sqls) if generated_sqls else 0 

        # 3. 部分匹配率（关键词匹配，阈值自我设定）
        def extract_keywords(sql):
            return set(re.findall(r'\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|HAVING)\b', sql.upper()))
        
        partial_matches = 0
        for gen, ref in zip(generated_sqls, reference_sqls):
            gen_keywords = extract_keywords(gen)
            ref_keywords = extract_keywords(ref)
            if not ref_keywords:
                continue
            overlap = len(gen_keywords.intersection(ref_keywords)) / len(ref_keywords)
            if overlap > 0.8:  # 超过80%关键词匹配
                partial_matches += 1
        
        partial_accuracy = partial_matches / len(generated_sqls) if generated_sqls else 0
        
        # 清理内存
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print(f"\n评估结果:")
        print(f"语法准确率：{parser_syntax_accuracy:.4f}")
        print(f"语义准确率: {semantic_accuracy:.4f}")
        print(f"部分匹配率（80%关键词）: {partial_accuracy:.4f}")
        
        return {
            "parser_syntax_accuracy": parser_syntax_accuracy,
            "eval_semantic_accuracy": semantic_accuracy, 
            "eval_partial_accuracy": partial_accuracy
        }
    
    except Exception as e:
        print(f"评估检查点失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def find_checkpoints(min_step=None, max_step=None):
    """查找所有检查点，可选择性过滤步数范围"""
    # 查找Ray保存的检查点
    checkpoints = []
    
    # 检查主目录
    if os.path.exists(CHECKPOINT_DIR):
        # 直接查找checkpoint-*目录
        for item in glob.glob(f"{CHECKPOINT_DIR}/checkpoint-*"):
            if os.path.isdir(item):
                if min_step is not None or max_step is not None:
                    try:
                        step = int(os.path.basename(item).split('-')[-1])
                        if (min_step is None or step >= min_step) and (max_step is None or step <= max_step):
                            checkpoints.append(item)
                    except:
                        checkpoints.append(item)
                else:
                    checkpoints.append(item)
                    
        # 向下一级目录查找
        for root, dirs, _ in os.walk(CHECKPOINT_DIR):
            for dir_name in dirs:
                if dir_name.startswith("checkpoint-"):
                    full_path = os.path.join(root, dir_name)
                    if full_path not in checkpoints:
                        if min_step is not None or max_step is not None:
                            try:
                                step = int(dir_name.split('-')[-1])
                                if (min_step is None or step >= min_step) and (max_step is None or step <= max_step):
                                    checkpoints.append(full_path)
                            except:
                                checkpoints.append(full_path)
                        else:
                            checkpoints.append(full_path)
    
    # 添加最终保存的模型
    final_model_path = "final_model"
    if os.path.exists(final_model_path):
        checkpoints.append(final_model_path)
    
    # 按检查点号排序
    def get_checkpoint_number(path):
        try:
            if "checkpoint-" in path:
                return int(path.split("checkpoint-")[-1])
            return float('inf')  # final_model放在最后
        except:
            return float('inf')
    
    checkpoints = sorted(checkpoints, key=get_checkpoint_number)
    
    return checkpoints

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="评估SQL生成模型检查点")
    parser.add_argument("--min_step", type=int, default=None, help="最小检查点步数")
    parser.add_argument("--max_step", type=int, default=None, help="最大检查点步数")
    parser.add_argument("--max_samples", type=int, default=None, help="评估样本数量上限")
    parser.add_argument("--checkpoint", type=str, default=None, help="指定单个检查点路径")
    args = parser.parse_args()
    
    print("开始评估模型检查点...")
    
    # 1. 加载验证数据集
    val_dataset = load_validation_data(use_full_dataset=True)
    
    # 2. 查找所有检查点或使用指定检查点
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            checkpoints = [args.checkpoint]
        else:
            print(f"指定的检查点不存在: {args.checkpoint}")
            return
    else:
        checkpoints = find_checkpoints(min_step=args.min_step, max_step=args.max_step)
    
    if not checkpoints:
        print(f"未找到任何检查点! 请检查路径: {CHECKPOINT_DIR}")
        return
    
    print(f"找到 {len(checkpoints)} 个检查点:")
    for i, cp in enumerate(checkpoints):
        print(f"  {i+1}. {cp}")
    
    # 3. 评估每个检查点
    results = {}
    for checkpoint in checkpoints:
        checkpoint_name = os.path.basename(checkpoint)
        print(f"\n===== 评估 {checkpoint_name} =====")
        result = evaluate_checkpoint(checkpoint, val_dataset, max_samples=args.max_samples)
        if result:
            results[checkpoint] = result
    
    # 4. 比较结果
    if results:
        print("\n===== 检查点性能比较 =====")
        print("| 检查点 | 语法准确率 | 语义准确率 | 部分匹配 |")
        print("|--------|------------|------------|----------|")
        
        for checkpoint, metrics in results.items():
            checkpoint_name = os.path.basename(checkpoint)
            syntax = metrics.get('eval_syntax_accuracy', 0)
            semantic = metrics.get('eval_semantic_accuracy', 0)
            partial = metrics.get('eval_partial_accuracy', 0)
            print(f"| {checkpoint_name} | {syntax:.4f} | {semantic:.4f} | {partial:.4f} |")
        
        # 找出最佳检查点
        best_checkpoint = max(
            results.items(),
            key=lambda x: x[1].get('eval_semantic_accuracy', 0)
        )[0]
        best_name = os.path.basename(best_checkpoint)
        best_metrics = results[best_checkpoint]
        
        print(f"\n最佳检查点: {best_name}")
        print(f"语法准确率: {best_metrics.get('eval_syntax_accuracy', 0):.4f}")
        print(f"语义准确率: {best_metrics.get('eval_semantic_accuracy', 0):.4f}")
        print(f"部分匹配率: {best_metrics.get('eval_partial_accuracy', 0):.4f}")
    else:
        print("没有成功评估任何检查点")

if __name__ == "__main__":
    main()