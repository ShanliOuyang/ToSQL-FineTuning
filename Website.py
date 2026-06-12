# 加载训练好的模型
import os
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
import datetime

# 假设第三题中训练好的模型保存路径（这里需要改成同文件夹下面的final_model文件夹)
model_checkpoint_path = '/data/lab/Project2/final_model'  # 请根据实际情况修改路径
# 检查模型路径是否存在
if not os.path.exists(model_checkpoint_path):
    raise FileNotFoundError(f"模型路径 {model_checkpoint_path} 不存在，请检查路径是否正确。")

model = AutoModelForCausalLM.from_pretrained(model_checkpoint_path)
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint_path)

def _chat_stream(model, tokenizer, query, history):
    conversation = []
    for query_h, response_h in history:
        conversation.append({"role": "user", "content": query_h})
        conversation.append({"role": "assistant", "content": response_h})
    conversation.append({"role": "user", "content": query})
    input_text = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = tokenizer([input_text], return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer=tokenizer, skip_prompt=True, timeout=60.0, skip_special_tokens=True
    )
    generation_kwargs = {
        **inputs,
        "streamer": streamer,
    }
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for new_text in streamer:
        yield new_text

def _launch_demo():
    def predict(_query, _chatbot, _task_history):
        print(f"User: {_query}")
        _chatbot.append((_query, ""))
        full_response = ""
        response = ""
        for new_text in _chat_stream(model, tokenizer, _query, history=_task_history):
            response += new_text
            _chatbot[-1] = (_query, response)

            yield _chatbot
            full_response = response

        print(f"History: {_task_history}")
        _task_history.append((_query, full_response))
        print(f"Qwen: {full_response}")

    def regenerate(_chatbot, _task_history):
        if not _task_history:
            yield _chatbot
            return
        item = _task_history.pop(-1)
        _chatbot.pop(-1)
        yield from predict(item[0], _chatbot, _task_history)

    def reset_user_input():
        return gr.update(value="")

    def reset_state(_chatbot, _task_history):
        _task_history.clear()
        _chatbot.clear()
        return _chatbot
    
    def save_conversation(_chatbot):
        """保存当前对话历史到文件"""
        if not _chatbot:
            return "没有对话可以保存"
        # 创建保存目录（如果不存在）
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_conversations")
        os.makedirs(save_dir, exist_ok=True)
        # 使用当前时间戳作为文件名
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(save_dir, f"conversation_{timestamp}.txt")
        
        # 将对话内容写入文件
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("# 文本转SQL对话记录\n\n")
            for i, (query, response) in enumerate(_chatbot):
                f.write(f"## 问题 {i+1}:\n")
                f.write(f"{query}\n\n")
                f.write(f"## SQL结果 {i+1}:\n")
                f.write(f"{response}\n\n")
                f.write("-" * 50 + "\n\n")
                
        return f"对话已保存到: {file_path}"
    
    background_image = "/data/lab/Project2/sustech.jpg"
    # 定义自定义CSS样式，设置背景图片
    custom_css = """
    body {
        background-color: #e6f0ff; /* 设置背景颜色 */
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-position: center;
    }
    .gradio-container {
        background-color: rgba(255, 255, 255, 0.85); /* 半透明白色背景，提高内容可读性 */
        border-radius: 10px;
        padding: 20px;
        max-width: 1000px;
        margin: 0 auto;
    }
    /* 标题文字加大 */
    h1, h2, h3, label {
        font-size: 22px !important;
        font-weight: bold;
    }
    """

    with gr.Blocks(css=custom_css) as demo:
        gr.Markdown("""\
<p align="center"><img src="https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/assets/logo/qwen2.5_logo.png" style="height: 120px"/><p>""")
        gr.Markdown(
            """\
<center><h1>Qwen2.5-Instruct 文本转SQL WebUI</h1></center>"""
        )

        chatbot = gr.Chatbot(label="Qwen", elem_classes="control-height")
        query = gr.Textbox(
            lines=2, 
            label="输入您的文本以生成SQL：",
            placeholder="将以下自然语言问题转换为SQL查询："
        )
        task_history = gr.State([])

        with gr.Row():
            submit_btn = gr.Button("🚀 发送")
            regen_btn = gr.Button("🤔️ 重新生成")
            empty_btn = gr.Button("🧹 清除历史")
            save_btn = gr.Button("💾 保存对话")

        # 添加保存结果的输出框
        save_output = gr.Textbox(label="保存状态：", interactive=False)

        submit_btn.click(
            predict, [query, chatbot, task_history], [chatbot], show_progress=True
        )
        submit_btn.click(reset_user_input, [], [query])
        empty_btn.click(
            reset_state, [chatbot, task_history], outputs=[chatbot], show_progress=True
        )
        regen_btn.click(
            regenerate, [chatbot, task_history], [chatbot], show_progress=True
        )
        # 添加保存按钮功能
        save_btn.click(save_conversation, inputs=[chatbot], outputs=[save_output])

        gr.Markdown("""\
<font size=3>注：此 WebUI 基于 Qwen2.5-Instruct 开发，用于文本转 SQL 任务。请文明使用，不好的我会删除。 \
""")

    demo.queue().launch(
        share=False,
        inbrowser=True,
        server_port=8000,
        server_name="127.0.0.1",
    )

if __name__ == "__main__":
    _launch_demo()