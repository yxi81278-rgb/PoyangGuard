# -*- coding: utf-8 -*-
"""
PoyangGuard - DeepSeek V4 文本推理客户端
=============================================================================

与 models/vlm.py 的分工：
  看图     → Qwen2.5-VL-7B（本地 GPU，零成本，数据不出域）
  文本推理 → DeepSeek V4（云端 API，约 0.02 元/次）

为什么 DeepSeek 可以但项目中没有看图的 DeepSeek 客户端？
  DeepSeek V4 是纯文本模型，不支持图片输入。
  所以看图走本地 Qwen-VL，文本推理走 DeepSeek。
  这恰好体现了多模型协同的架构优势。

面试考点：OpenAI 兼容协议
  问：为什么用 OpenAI 的 Python SDK 调 DeepSeek？
  答：DeepSeek 的 API 是 OpenAI 兼容格式——地址和模型名不同，
      但消息格式、参数名完全一样。切换只需改 base_url 和 model_name。
      这也是为什么我用 DeepSeek 的 API key 填在 OPENAI_API_KEY 里。
"""
from openai import OpenAI
# OpenAI 官方 Python SDK——因为 DeepSeek 兼容 OpenAI 协议
# import 写在文件开头（不是 vlm.py 那样的延迟加载）：
#   因为 llm.py 的唯一作用就是调 DeepSeek，不存在"用 Qwen 替代"的情况。
#   如果没装 openai 包，就应该直接报错。

from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL_NAME
# 来自 config.py 的配置（你填了 DeepSeek API key）


class DeepSeekClient:
    """
    DeepSeek V4 文本推理客户端。

    面试考点：为什么单独封装一个 DeepSeekClient 而不是直接用 OpenAI 类？
      答：封装后对外暴露统一的 chat() 方法，隐藏底层 SDK 细节。
          以后 DeepSeek 推出自己的 SDK，只需改这个类，所有调用方不受影响。
          这也是依赖倒置的体现。

    使用方式：
      client = DeepSeekClient()
      response = client.chat(
          system_prompt="你是一个专家",
          user_message="分析这些数据",
          temperature=0.1,
          max_tokens=800
      )
    """

    def __init__(self):
        """
        初始化 DeepSeek 客户端。

        面试考点：字典解包（dictionary unpacking）
          问：为什么用 client_kwargs 字典而不是直接写参数？
          答：base_url 可能为空（直接用官方地址时不传这个参数）。
              用字典可以动态决定传哪些参数：
              - 有 base_url → 传两个参数
              - 没有 base_url → 只传一个参数
              直接写死 base_url="" 传空字符串可能导致 API 报错。
        """
        # 第 1 步：准备参数字典
        client_kwargs = {"api_key": OPENAI_API_KEY}
        # OPENAI_API_KEY: 来自 config.py，是 DeepSeek 的 API key

        # 第 2 步：如果有 base_url，加进字典
        if OPENAI_BASE_URL:
            # if 字符串 → 非空为 True，空串为 False
            client_kwargs["base_url"] = OPENAI_BASE_URL
            # base_url = "https://api.deepseek.com"
            # 告诉 OpenAI SDK："别去 openai.com，去 deepseek.com"

        # 第 3 步：**字典解包 → 创建客户端
        self.client = OpenAI(**client_kwargs)
        # **client_kwargs 的效果：
        #   OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com")
        # 等价于显式写参数，但更灵活

        # 第 4 步：存模型名
        self.model = OPENAI_MODEL_NAME
        # 你填的是 "deepseek-chat"（或 "deepseek-v4-pro"）

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.1,    # 默认低温度 = 稳定输出
        max_tokens: int = 2000,       # 默认 2000 token 上限
    ) -> str:
        """
        发送对话请求，返回模型回复文本。

        和 vlm.py 里 Qwen 版本的关键区别：
          - 没有图片处理（没有 PIL、base64）
          - messages 的 content 是纯字符串（不是列表）
          - 因为是纯文本模型，不需要传图

        Args:
            system_prompt: 系统指令（角色设定 + 领域知识）
            user_message:  用户消息（具体的分析任务）
            temperature:   随机度（0=确定 1=创意）。防汛场景用 0.1
            max_tokens:    最大输出长度（防止超长输出烧钱）

        Returns:
            str: 模型回复的文本
        """
        # ----------------------------------------------------------
        # 调用 OpenAI 兼容 API
        # ----------------------------------------------------------
        response = self.client.chat.completions.create(
            model=self.model,                 # 模型名，如 "deepseek-chat"
            messages=[
                # system 消息：设定角色 + 行为约束
                # 模型不回复这条，但会受它影响
                {"role": "system", "content": system_prompt},
                # user 消息：具体的任务输入
                # 这条触发模型实际回复
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,          # 控制随机程度
            max_tokens=max_tokens,            # 输出长度上限
        )

        # ----------------------------------------------------------
        # 从多层嵌套的响应对象中取出回复文本
        # ----------------------------------------------------------
        # response 的结构（简化）：
        #   response
        #     .choices         ← 列表，通常只有一个元素
        #       [0]            ← 第一个选择
        #         .message     ← 消息对象
        #           .content   ← 回复的文本内容
        return response.choices[0].message.content


# ============================================================
# 单例 — 全局共享一个 DeepSeek 客户端
# ============================================================
# 面试高频考点：单例模式（Singleton Pattern）
#   问：为什么只创建一个 DeepSeekClient 而不是每次 new？
#   答：客户端对象内部维护了 HTTP 连接池。
#       频繁创建 = 频繁 TCP 握手 = 延迟增加 + 资源浪费。
#       模块级单例 = 连接复用 = 低延迟 + 资源高效。
#
#   Python 里单例最简单的实现方式：模块级全局变量 + 工厂函数。
#   因为 Python 模块在进程中只导入一次，天然的"整个应用就一份"。

_deepseek_client: DeepSeekClient | None = None
# DeepSeekClient | None: Python 3.10+ 联合类型标注
# 等价于 Optional[DeepSeekClient]
# 初始值为 None——延迟初始化，首次调用才创建


def get_deepseek_client() -> DeepSeekClient:
    """
    获取 DeepSeek 客户端单例。

    逻辑："有就复用，没有就创建"

    面试考点：global 关键字
      问：为什么不写 global 会怎样？
      答：Python 在函数内对变量赋值时，默认创建局部变量。
          不写 global，_deepseek_client = DeepSeekClient() 会创建
          一个同名局部变量，外层那个永远保持 None。
          每次调用都重新创建 = 单例失败。
    """
    global _deepseek_client
    # global: 告诉 Python "我要修改外层的 _deepseek_client，不是创建局部变量"

    if _deepseek_client is None:
        # None 判断：用 is 而不是 ==
        # is 比较身份（是否同一对象），== 比较值
        # None 是单例，用 is 更快更安全
        _deepseek_client = DeepSeekClient()

    return _deepseek_client
