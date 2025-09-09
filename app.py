import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
# 把 检索器 (retriever) 和 问答逻辑 (QA chain) 组合起来，可以理解为 “文档检索 + LLM回答” 的流水线
# 输入：用户的问题（query），先用 retriever 从向量数据库里找相关文档，把检索到的文档交给下游的 LLM 处理，输出：LLM 根据文档生成的答案
from langchain.chains import create_retrieval_chain
# 定义 如何把检索到的文档塞给 LLM，stuff：把所有检索到的文档 直接拼接 到 prompt 里，喂给模型
# 其他方式：map_reduce：逐个处理后再合并，refine：逐步改进答案
from langchain.chains.combine_documents import create_stuff_documents_chain
# 定义 Prompt 模板，类似一个“模版字符串”，里面可以插变量。它保证了：LLM 看到的输入是结构化的，不是乱糟糟拼接的
from langchain_core.prompts import ChatPromptTemplate

# 解决嵌套事件循环的问题，让两个想要控制异步操作的库能够同时工作，而不会互相冲突
import nest_asyncio
# 允许在已有的事件循环中创建新的事件循环
# Streamlit 在后台运行时有自己的线程和事件循环，Google Generative AI 的库想要创建自己的异步客户端和事件循环，正常情况下，Python 不允许嵌套的事件循环
# 它修改了Python的asyncio行为，允许在已存在的事件循环中再创建新的事件循环，这样 Streamlit 和 Google AI 库就可以和谐共存
nest_asyncio.apply()

from dotenv import load_dotenv
load_dotenv()

st.title("RAG Application using Gemini Pro")

loader = PyPDFLoader("attention is all you need.pdf")
data = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
docs = text_splitter.split_documents(data)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = Chroma.from_documents(documents=docs,embedding=embeddings)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":2})

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, max_tokens=500)

query = st.chat_input("Ask me anything:")
prompt = query

system_prompt = (
    "You are an assistant for question-answering tasks"
    "Use the following pieces of retrieved context to answer"
    "if you don't know the answer, say that you don't know"
    "Keep the answer concise"
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system",system_prompt),
        ("human","{input}")
    ]
)

if query:
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever,question_answer_chain)

    response = rag_chain.invoke({"input":query})
    print(response["answer"])

    st.write(response["answer"])