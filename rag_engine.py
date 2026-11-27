import os
import uuid
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


class SiliconFlowEmbeddingFunction(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        api_key = os.getenv("SILICONFLOW_API_KEY")
        url = "https://api.siliconflow.cn/v1/embeddings"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data = {"model": "BAAI/bge-m3", "input": input}
        response = requests.post(url, headers=headers, json=data)
        return [item["embedding"] for item in response.json()["data"]]


client = chromadb.PersistentClient(path="./my_pdf_db")


def process_document(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        if page.extract_text():
            full_text += page.extract_text() + "\\n"

    cleaned_text = full_text.replace("\\n", "")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=30,
        separators=["\\n\\n", "\\n", "。", "！", "？", "，", " ", ""]
    )
    chunks = text_splitter.split_text(cleaned_text)

    collection = client.get_or_create_collection(
        name="zuchen_db", embedding_function=SiliconFlowEmbeddingFunction()
    )

    session_id = str(uuid.uuid4())[:8]
    ids = [f"{session_id}_{i}" for i in range(len(chunks))]

    # ================= 新增：给每个块贴上来源标签 =================
    # 提取文件名
    file_name = os.path.basename(pdf_path)
    # 创建一个元数据列表，里面全是同样的文件名（代表这些块都来自这个文件）
    metadatas = [{"source": file_name} for _ in range(len(chunks))]

    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas  # 把标签加进去！
    )
    return len(chunks)


# ================= 新增：清空数据库功能 =================
def clear_database():
    try:
        client.delete_collection(name="zuchen_db")
        return "🗑️ 知识库已成功清空，所有历史数据已删除。"
    except Exception as e:
        # 如果数据库本来就是空的，也会触发这里，直接返回提示
        return "当前知识库已经是空的了。"


def ask_question(query_text, chat_history=None):
    # 获取集合（如果为空，不会崩溃，但下面会拦截）
    collection = client.get_or_create_collection(
        name="zuchen_db", embedding_function=SiliconFlowEmbeddingFunction()
    )

    # ================= 新增：拦截空数据库 =================
    if collection.count() == 0:
        return "知识库目前是空的，请先在左侧上传 PDF 文档哦！", "无参考资料"

    # 1. 粗排
    results = collection.query(query_texts=[query_text], n_results=10)
    documents = results['documents'][0]

    if not documents:
        return "没有检索到相关资料，请尝试换个问法。", "无参考资料"

    # 2. 精排 Rerank
    rerank_url = "https://api.siliconflow.cn/v1/rerank"
    headers = {
        "Authorization": f"Bearer {os.getenv('SILICONFLOW_API_KEY')}",
        "Content-Type": "application/json"
    }
    rerank_data = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": query_text,
        "documents": documents,
        "top_n": 3
    }
    rerank_response = requests.post(rerank_url, headers=headers, json=rerank_data)
    rerank_results = rerank_response.json()["results"]

    # 1. 先提取粗排结果里的所有 Metadata
    metadatas = results['metadatas'][0] if results.get('metadatas') else []

    final_texts = []
    source_files = []

    # 2. 根据 rerank 返回的 index，去原数据里取文本和 metadata
    for item in rerank_results:
        original_index = item["index"]
        final_texts.append(documents[original_index])

        # 匹配对应的源文件
        if metadatas and len(metadatas) > original_index:
            meta = metadatas[original_index]
            if meta and "source" in meta:
                source_files.append(meta["source"])
            else:
                source_files.append("未知文件")
        else:
            source_files.append("未知文件")

    retrieved_text = "\\\\n\\\\n".join(final_texts)

    # 提取第一块参考资料的来源文件
    source_file = source_files[0] if source_files else "未知文件"

    # 3. 处理历史对话
    history_text = ""
    if chat_history:
        for msg_pair in chat_history[-3:]:
            if isinstance(msg_pair, (list, tuple)):
                history_text += f"用户: {msg_pair[0]}\\nAI: {msg_pair[1]}\\n"
            elif isinstance(msg_pair, dict):
                if msg_pair.get("role") == "user":
                    history_text += f"用户: {msg_pair.get('content')}\\n"
                elif msg_pair.get("role") == "assistant":
                    history_text += f"AI: {msg_pair.get('content')}\\n"

    prompt = f"""
    你是一个严谨的知识库助手。请结合【历史对话】和【参考资料】回答问题。
    **特别注意**：如果参考资料中有无意义的网址或乱码，请忽略。

    【历史对话】
    {history_text}

    【参考资料】
    {retrieved_text}

    【用户问题】
    {query_text}
    """
    return prompt, retrieved_text, source_file  # 注意这里多返回了一个值