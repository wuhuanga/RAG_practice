"""
简单的RAG应用演示 - 对比RAG与原始模型在事实准确性上的差异
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 加载环境变量
load_dotenv()

class SimpleRAGApplication:
    """简单的RAG应用实现"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        use_local: bool = False
    ):
        """
        初始化RAG应用
        
        Args:
            api_key: API密钥（从环境变量读取）
            base_url: API基础URL（从环境变量读取）
            model_name: 模型名称
            embedding_model: 嵌入模型名称
            use_local: 是否使用本地模型（Ollama）
        """
        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None
        
        # 从环境变量或参数获取配置
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
        self.temperature = float(os.getenv("TEMPERATURE", "0"))
        
        # 初始化模型
        if use_local:
            # 使用本地模型（Ollama）
            ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            ollama_model = os.getenv("OLLAMA_MODEL", "llama2")
            
            self.llm = Ollama(
                base_url=ollama_host,
                model=ollama_model,
                temperature=self.temperature
            )
            # 使用开源的嵌入模型
            self.embeddings = HuggingFaceEmbeddings(
                model_name=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            )
            print(f"使用本地模型: {ollama_model} at {ollama_host}")
        else:
            # 检查API配置
            if not self.api_key:
                raise ValueError(
                    "API密钥未设置！请设置环境变量 OPENAI_API_KEY 或在 .env 文件中配置"
                )
            
            # 使用OpenAI兼容的API
            self.llm = ChatOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model_name,
                temperature=self.temperature
            )
            
            # 配置嵌入模型
            if self.base_url == "https://api.openai.com/v1":
                # 官方OpenAI API
                self.embeddings = OpenAIEmbeddings(
                    api_key=self.api_key,
                    model=self.embedding_model
                )
            else:
                # 第三方API，使用开源嵌入模型
                print(f"检测到自定义API端点: {self.base_url}")
                print("使用本地嵌入模型以确保兼容性")
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
                )
            
            print(f"使用API模型: {self.model_name}")
            print(f"API端点: {self.base_url}")
            print(f"嵌入模型: {self.embedding_model if self.base_url == 'https://api.openai.com/v1' else 'HuggingFace本地嵌入'}")
    
    def create_knowledge_base(self, documents: List[Dict[str, str]]):
        """
        创建知识库
        
        Args:
            documents: 文档列表，每个文档包含 'content' 和 'metadata'
        """
        # 创建Document对象
        docs = [
            Document(page_content=doc['content'], metadata=doc.get('metadata', {}))
            for doc in documents
        ]
        
        # 文本分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "!", "？", "，", " ", ""],
            keep_separator=False
        )
        
        split_docs = text_splitter.split_documents(docs)
        
        # 创建向量存储
        self.vectorstore = FAISS.from_documents(
            documents=split_docs,
            embedding=self.embeddings
        )
        
        # 创建检索器
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # 返回最相关的3个片段
        )
        
        # 自定义提示模板
        prompt_template = """基于以下提供的上下文信息回答问题。如果上下文中没有相关信息，请明确说明"根据提供的信息无法回答"。不要编造信息。

上下文信息：
{context}

问题：{question}

回答："""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # 创建问答链
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
    def query_with_rag(self, question: str) -> Dict[str, any]:
        """
        使用RAG查询
        
        Args:
            question: 用户问题
            
        Returns:
            包含答案和源文档的字典
        """
        if not self.qa_chain:
            raise ValueError("知识库尚未创建，请先调用create_knowledge_base()")
        
        result = self.qa_chain({"query": question})
        
        # 提取相关文档片段
        sources = []
        for doc in result.get('source_documents', []):
            sources.append({
                'content': doc.page_content[:200] + "...",  # 截取前200字符
                'metadata': doc.metadata
            })
        
        return {
            'answer': result['result'],
            'sources': sources
        }
    
    def query_without_rag(self, question: str) -> str:
        """
        不使用RAG的原始模型查询
        
        Args:
            question: 用户问题
            
        Returns:
            模型的直接回答
        """
        # 直接使用LLM回答，没有额外的上下文
        prompt = f"请回答以下问题：\n\n{question}\n\n回答："
        response = self.llm.invoke(prompt)
        
        # 处理不同类型的响应
        if hasattr(response, 'content'):
            return response.content
        else:
            return str(response)
    
    def compare_responses(self, question: str) -> Dict[str, any]:
        """
        对比RAG和非RAG的回答
        
        Args:
            question: 用户问题
            
        Returns:
            包含两种方式回答的对比结果
        """
        # 获取原始模型回答
        raw_answer = self.query_without_rag(question)
        
        # 获取RAG增强的回答
        rag_result = self.query_with_rag(question)
        
        return {
            'question': question,
            'raw_model_answer': raw_answer,
            'rag_answer': rag_result['answer'],
            'retrieved_sources': rag_result['sources']
        }


def demo_rag_application():
    """演示RAG应用的使用"""
    
    # 检查环境配置
    print("检查环境配置...")
    print(f"API_KEY: {'已设置' if os.getenv('OPENAI_API_KEY') else '未设置'}")
    print(f"BASE_URL: {os.getenv('OPENAI_BASE_URL', '未设置(将使用默认)')}")
    print(f"MODEL: {os.getenv('OPENAI_MODEL', '未设置(将使用默认)')}")
    
    # 询问使用方式
    use_local = False
    if not os.getenv('OPENAI_API_KEY'):
        print("\n未检测到API密钥。")
        choice = input("是否使用本地模型(Ollama)? (y/n): ").lower()
        use_local = choice == 'y'
        
        if not use_local:
            print("\n请在.env文件中配置以下内容：")
            print("OPENAI_API_KEY=your_api_key")
            print("OPENAI_BASE_URL=https://api.openai.com/v1  # 或其他兼容端点")
            print("OPENAI_MODEL=gpt-3.5-turbo")
            return
    
    # 1. 准备示例知识库文档
    # 这些是虚构的公司信息，用于演示
    knowledge_base_documents = [
        {
            'content': """
            TechCorp公司成立于2018年，总部位于北京中关村科技园。
            公司专注于人工智能和大数据技术的研发与应用。
            目前员工人数超过500人，其中研发人员占比70%。
            公司的主要产品包括智能客服系统、数据分析平台和AI训练框架。
            """,
            'metadata': {'source': 'company_intro.txt', 'year': 2024}
        },
        {
            'content': """
            TechCorp在2023年完成了B轮融资，融资金额为5000万美元。
            投资方包括红杉资本、IDG资本和创新工场。
            本轮融资将主要用于产品研发、市场拓展和团队建设。
            公司计划在2024年推出新一代的AI平台产品。
            """,
            'metadata': {'source': 'financing_news.txt', 'year': 2023}
        },
        {
            'content': """
            TechCorp的核心技术团队来自清华大学、北京大学等顶级高校。
            CTO张博士曾在Google和Microsoft担任高级研究员。
            公司已申请专利120项，其中发明专利80项。
            在自然语言处理和计算机视觉领域处于行业领先地位。
            """,
            'metadata': {'source': 'tech_team.txt', 'year': 2024}
        },
        {
            'content': """
            TechCorp的主要客户包括多家世界500强企业。
            公司的智能客服系统已服务超过1000万终端用户。
            数据分析平台每日处理数据量超过10TB。
            客户满意度达到95%以上，续约率超过90%。
            """,
            'metadata': {'source': 'business_data.txt', 'year': 2024}
        }
    ]
    
    # 2. 初始化RAG应用
    print("\n初始化RAG应用...")
    try:
        rag_app = SimpleRAGApplication(use_local=use_local)
    except Exception as e:
        print(f"初始化失败: {e}")
        return
    
    # 3. 创建知识库
    print("创建知识库...")
    rag_app.create_knowledge_base(knowledge_base_documents)
    
    # 4. 测试问题列表
    test_questions = [
        "TechCorp公司什么时候成立的？",
        "TechCorp的B轮融资金额是多少？",
        "TechCorp的CTO是谁？他的背景如何？",
        "TechCorp有多少项专利？",
        "TechCorp的主要竞争对手是谁？",  # 知识库中没有的信息
        "TechCorp的年收入是多少？"  # 知识库中没有的信息
    ]
    
    # 5. 对比测试
    print("\n" + "="*80)
    print("开始对比测试 - RAG vs 原始模型")
    print("="*80)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n问题 {i}: {question}")
        print("-" * 60)
        
        comparison = rag_app.compare_responses(question)
        
        print("\n【原始模型回答】:")
        print(comparison['raw_model_answer'])
        
        print("\n【RAG增强回答】:")
        print(comparison['rag_answer'])
        
        print("\n【检索到的相关文档片段】:")
        for j, source in enumerate(comparison['retrieved_sources'], 1):
            print(f"  片段{j}: {source['content'][:100]}...")
            print(f"  来源: {source['metadata']}")
        
        print("\n" + "="*80)
        
        # 可选：等待用户输入继续
        # input("按Enter继续下一个问题...")


def analyze_hallucination_reduction():
    """分析RAG对幻觉现象的缓解效果"""
    
    print("\n" + "="*80)
    print("RAG对'幻觉'现象的缓解作用分析")
    print("="*80)
    
    analysis = """
    通过上述对比测试，我们可以观察到RAG在减少"幻觉"方面的几个关键优势：
    
    1. **事实准确性提升**
       - RAG基于实际文档内容回答，避免了模型"编造"信息
       - 当知识库中有相关信息时，RAG能提供准确的事实性答案
    
    2. **可追溯性**
       - RAG的每个答案都有明确的信息来源
       - 用户可以验证答案的可靠性，查看原始文档
    
    3. **承认知识边界**
       - 当知识库中没有相关信息时，RAG会明确说明"无法回答"
       - 而原始模型可能会基于训练数据"猜测"答案
    
    4. **上下文相关性**
       - RAG能够基于特定领域的知识库提供专业回答
       - 减少了通用模型可能产生的不相关或错误推理
    
    5. **实时更新能力**
       - 知识库可以随时更新，确保信息的时效性
       - 不需要重新训练模型就能获得最新信息
    
    **典型的幻觉场景对比：**
    
    场景1 - 具体数据查询：
    - 原始模型：可能提供看似合理但实际错误的数字
    - RAG模型：准确返回知识库中的数据或承认没有该信息
    
    场景2 - 人物信息查询：
    - 原始模型：可能混淆不同人物的信息或编造背景
    - RAG模型：基于文档提供准确的人物描述
    
    场景3 - 时间相关查询：
    - 原始模型：可能提供过时或错误的时间信息
    - RAG模型：返回知识库中记录的准确时间
    """
    
    print(analysis)


if __name__ == "__main__":
    # 加载环境变量
    env_path = ".env"
    if os.path.exists(env_path):
        print(f"加载环境配置文件: {env_path}")
        load_dotenv(env_path, override=True)
    else:
        print("未找到.env文件，将使用环境变量或默认配置")
    
    print("="*80)
    print("RAG应用演示 - 对比幻觉缓解效果")
    print("="*80)
    
    # 运行演示
    try:
        demo_rag_application()
        analyze_hallucination_reduction()
    except Exception as e:
        print(f"\n错误：{e}")
        print("\n请确保已安装所需依赖：")
        print("pip install langchain langchain-community langchain-openai chromadb faiss-cpu tiktoken python-dotenv sentence-transformers")
        print("\n如果使用API，请在.env文件中配置：")
        print("OPENAI_API_KEY=your_api_key")
        print("OPENAI_BASE_URL=https://api.openai.com/v1  # 或其他兼容端点")
        print("\n如果使用本地模型，请确保已安装并运行Ollama")