import gradio as gr
import os
from rag_engine import process_document, ask_question, clear_database
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

deepseek_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)


def handle_upload(file):
    if file is None:
        return "请先上传一个 PDF 文件。"
    try:
        file_path = file.name if hasattr(file, 'name') else file
        if not file_path.lower().endswith('.pdf'):
            return "❌ 目前只支持 PDF 格式的文件哦，请重新选择。"

        chunk_count = process_document(file_path)
        return f"✅ 解析成功！文档已被切分为 {chunk_count} 块，可以提问了。"
    except Exception as e:
        return f"❌ 解析失败，该 PDF 可能损坏或加密：{str(e)}"


def handle_chat(message, history_text):
    if not message:
        return "", history_text

    try:
        simple_history = []
        if history_text:
            lines = history_text.strip().split("\\n\\n")
            for line in lines[-5:]:
                if "【你】:" in line:
                    simple_history.append({"role": "user", "content": line.replace("【你】:", "").strip()})

        # 注意这里：接收了 3 个返回值
        prompt, retrieved_text, source_file = ask_question(message, simple_history)

        if retrieved_text == "无参考资料" or "知识库目前是空的" in prompt:
            new_history = history_text + f"\\n\\n【你】: {message}\\n\\n【AI】: {prompt}"
            return "", new_history

        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        answer = response.choices[0].message.content

        # 注意这里：去掉了 Emoji，加上了 source_file
        new_history = history_text + f"\\n\\n【你】: {message}\\n\\n【AI】: {answer}\\n\\n> [溯源参考] 来源文件：{source_file}\\n> {retrieved_text[:100].strip()}..."

        return "", new_history
    except Exception as e:
        new_history = history_text + f"\\n\\n【你】: {message}\\n\\n【AI】: 抱歉，系统出错了：{str(e)}"
        return "", new_history


with gr.Blocks(title="我的专属知识库 AI") as demo:
    gr.Markdown("## 📚 个人私有化知识库问答系统 (V5.0)")
    gr.Markdown("已支持：Rerank重排 | 多轮对话记忆 | 引用溯源 | 防崩溃机制")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="上传 PDF 文档", file_types=[".pdf"])
            upload_button = gr.Button("开始解析并入库", variant="primary")
            clear_db_button = gr.Button("🗑️ 清空当前知识库", variant="stop")
            upload_status = gr.Textbox(label="操作状态", interactive=False)

        with gr.Column(scale=2):
            chat_display = gr.Textbox(label="与文档对话", lines=22, interactive=False)
            msg_input = gr.Textbox(label="输入你的问题", placeholder="在这里打字然后按回车...")
            clear_button = gr.ClearButton([msg_input, chat_display], value="清空聊天记录")

    upload_button.click(handle_upload, inputs=file_input, outputs=upload_status)
    clear_db_button.click(clear_database, inputs=[], outputs=upload_status)
    msg_input.submit(handle_chat, inputs=[msg_input, chat_display], outputs=[msg_input, chat_display])

if __name__ == "__main__":
    demo.launch()