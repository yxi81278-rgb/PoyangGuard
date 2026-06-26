# -*- coding: utf-8 -*-
"""
PoyangGuard - VLM 视觉语言模型封装 v2.0
=============================================================================

看图任务统一走本地 Qwen2.5-VL-7B（你的 RTX 3090 24GB 跑 FP16，约 14GB 显存）。

v2.0 新增（方向 A — 大坝形变检测）：
  原有：analyze_water_level() — 分析两张图的水位变化
  新增：analyze_dam_safety()  — 分析单张图的坝体结构异常（裂缝、管涌、形变）

与 models/llm.py 的分工：
  看图      → Qwen2.5-VL-7B（本地 GPU，零成本，数据不出域）
  文本推理  → DeepSeek V4（云端 API，约 0.02 元/次）

面试考点：多模型分层（Heterogeneous Model Scheduling）
  问：为什么视觉和推理用不同模型？
  答：视觉理解需要 VLM（Vision Language Model），本地 Qwen-VL 开源免费；
      纯文本推理 DeepSeek V4 更强。能力解耦后各自选最优模型，成本最低。
      这在大模型应用开发里叫"异构模型调度"。

面试考点：为什么要做这一层抽象（封装）？
  答：Agent Node 只依赖 get_vlm_client() 接口，不依赖具体实现。
      换模型时只改这个文件或 config.py，Node 代码一行不动。
      这叫"依赖倒置原则"（SOLID 的 D）。
"""

import json
# json: Python 标准库，处理 JSON 字符串 ↔ Python 字典的互转
# 用于解析 VLM 返回的 JSON 格式输出

from typing import Optional
# Optional: 类型提示——可以是具体值也可以是 None

from pydantic import BaseModel, Field
# Pydantic: 数据校验库
#   BaseModel: 带校验的数据结构基类
#   Field: 描述每个字段的元信息（默认值、描述文本）
#   创建对象时自动进行类型校验——不合法的数据当场拦截
#   面试考点：为什么 Pydantic 比 dataclass 更好？
#     答：Pydantic 做运行时校验（类型不对直接报错），dataclass 只是类型提示。
#         Pydantic 还能从 JSON dict 自动解析（ChangeDetectionResult(**data)），
#         并且 Field 的 description 可以作为 prompt 的一部分喂给 LLM/VLM。


# ============================================================
# ChangeDetectionResult — 水位变化检测的结构化输出
# ============================================================
# 面试考点：为什么要约束 VLM 的输出格式？
#   答：LLM/VLM 输出是自由文本，直接解析容易出错。
#       用 Pydantic 定义 Schema（字段名 + 类型 + 描述），
#       VLM 按这个格式输出 JSON，解析就不会出错。
#       这在大模型应用开发里叫"结构化输出"（Structured Output）。
class ChangeDetectionResult(BaseModel):
    """
    VLM 分析两张图像后返回的结构化结果。

    每个字段都有：
      - 类型标注（Optional[str] / list[dict]）
      - 默认值（None 或 ""）
      - description 描述——既给人看，也给 LLM 看（LLM 会读 description 理解输出要求）

    面试考点：为什么 water_level 用 str 而不是 float？
      答：VLM 输出的是自然语言"上涨约 0.3 米"而不是纯数字 0.3。
          先宽容接收（str），后续 Node 里用正则提取数字。
          这是"宽松输入、严格输出"的设计哲学——Robustness Principle。
    """

    # 当前图像的水位标记描述
    # Optional[str] = 可以是字符串（"3.2m处"）或 None（看不清）
    current_water_level_mark: Optional[str] = Field(
        default=None,
        description="当前图像中水位标记点的位置描述，如'水位线在大坝刻度 3.2m 处'"
    )

    # 上一张图像的水位标记描述
    previous_water_level_mark: Optional[str] = Field(
        default=None,
        description="上一张图像中水位标记点的位置描述"
    )

    # 水位变化的估计
    # 存 str 而非 float：VLM 输出的是自然语言"上涨约0.3米"不是纯数字
    # 先宽容接收（str），后续 Node 里用正则提取数字
    water_level_change_estimate: Optional[str] = Field(
        default=None,
        description="水位变化的估计，如'上涨约0.3米''无明显变化'"
    )

    # 检测到的变化区域列表
    # list[dict]: 列表中每个元素是一个字典，包含 area/change_type/severity
    # default_factory=list: 每次创建新对象都调 list() 生成空列表
    #   （不能用 default=[]，因为 [] 是可变对象，多个实例会共享同一个列表——Python 经典陷阱）
    changes_detected: list[dict] = Field(
        default_factory=list,
        description=(
            "检测到的变化区域列表。每项包含: "
            "area (str): 区域描述，"
            "change_type (str): 变化类型，"
            "severity (str): 严重程度 low/medium/high/critical"
        )
    )

    # 整体评估
    # 自然语言总结，如"水位上涨约0.3米，坝体无明显异常"
    overall_assessment: Optional[str] = Field(
        default=None,
        description="对两张图像变化的整体评估，自然语言总结"
    )

    # 置信度
    # "high" = 很确定 / "medium" = 基本确定 / "low" = 不太确定（可能是光照/阴影伪影）
    confidence: Optional[str] = Field(
        default="medium",
        description="该分析结果的置信度: high/medium/low"
    )


# ============================================================
# DamSafetyResult — 大坝安全检测的结构化输出（v2.0 新增 — 方向 A）
# ============================================================
# 面试考点：为什么新增一个 Pydantic Model 而不是复用 ChangeDetectionResult？
#   答：ChangeDetectionResult 是对比两张图的差异（时序变化检测），
#       DamSafetyResult 是分析单张图的坝体结构（空间异常检测）。
#       处理逻辑不同、字段不同、prompt 不同。
#       两个 Model 各司其职——单一职责原则。
class DamSafetyResult(BaseModel):
    """
    VLM 分析单张坝体图像后返回的结构化结果。

    面试考点：和 ChangeDetectionResult 的区别？
      答：水位检测需要两张图对比，坝体检测只需要一张图。
          坝体检测更关注"这张图里有没有看起来不正常的地方"。
          这在计算机视觉里是"异常检测"（Anomaly Detection）范式。
    """

    # 坝体异常区域列表
    # 面试考点：为什么 anomaly_type 用了枚举值（crack/seepage/...）？
    #   答：后续 Node 3 做风险评估时需要知道具体的异常类型。
    #       裂缝和管涌的危险程度不同、应对方式不同。
    #       如果只存"有异常"而不分类，下游无法做精确判断。
    anomalies: list[dict] = Field(
        default_factory=list,
        description=(
            "检测到的大坝异常区域列表。每项包含: "
            "anomaly_type (str): 异常类型 crack/seepage/deformation/vegetation_change, "
            "confidence (float): 置信度 0.0-1.0, "
            "description (str): 异常描述, 如'大坝左岸距坝顶约5m处发现疑似纵向裂缝', "
            "severity (str): 严重程度 low/medium/high/critical"
        )
    )

    # 大坝整体安全评估
    dam_condition: Optional[str] = Field(
        default=None,
        description="大坝整体状况评估: normal(正常)/attention(需关注)/concerning(可疑)/dangerous(危险)"
    )

    # 置信度
    confidence: Optional[str] = Field(
        default="medium",
        description="该分析结果的置信度: high/medium/low"
    )


# ============================================================
# QwenVLMClient — Qwen2.5-VL-7B 客户端封装
# ============================================================
class QwenVLMClient:
    """
    本地 Qwen2.5-VL-7B 封装。支持两种分析模式：
      1. analyze_water_level(current_img, previous_img) → ChangeDetectionResult
         — 两张图对比，分析水位线变化
      2. analyze_dam_safety(image_path) → DamSafetyResult
         — 单张图分析，检测坝体结构异常

    使用方式：
      client = QwenVLMClient()
      water_result = client.analyze_water_level("img1.jpg", "img2.jpg")
      dam_result = client.analyze_dam_safety("img1.jpg")

    面试考点：为什么用延迟加载（__init__ 不加载模型，analyze_* 时才加载）？
      答：Qwen-VL 模型加载一次需要 10-15 秒、14GB 显存。
          如果 import models.vlm 时就加载，每次启动应用都要等。
          延迟加载 = 首次调用时才加载 → 应用启动快、按需使用显存。
          这是"懒加载"（Lazy Initialization）模式。
    """

    def __init__(self):
        """
        构造函数只初始化占位属性，不加载模型。
        模型在首次调用 analyze_water_level() 或 analyze_dam_safety() 时才加载。
        """
        self.model = None       # transformers 模型对象（延迟初始化）
        self.processor = None   # transformers 处理器对象（延迟初始化）
        self._loaded = False    # 标记模型是否已加载

    def _ensure_loaded(self):
        """
        确保模型已加载。如果还没加载，现在加载。

        面试考点：为什么用 _ensure_loaded 而不是在每个方法里重复写？
          答：DRY 原则（Don''t Repeat Yourself）。
              所有公开方法（analyze_water_level、analyze_dam_safety）
              都只需要调一次 _ensure_loaded()，不用各自写加载逻辑。
              以后如果模型加载方式改变（如从 HF hub 换成本地路径），
              只改这一个方法。
        """
        if self._loaded:
            return  # 已加载，直接返回（幂等操作）

        from config import QWEN_MODEL_PATH
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        # transformers: HuggingFace 的模型加载库（pip install transformers）
        # Qwen2VLForConditionalGeneration: Qwen2-VL 的条件生成模型类
        # AutoProcessor: 自动匹配模型的处理器（负责图片预处理 + tokenizer）
        # 面试考点：为什么用 AutoProcessor 而不是手动处理？
        #   答：AutoProcessor 自动匹配模型对应的 processor 类型，
        #       自动做图像缩放、归一化、tokenize。手动处理极易出错。
        #       这是 HuggingFace 生态的"自动挡"设计。

        print(f"[VLM] Loading Qwen2.5-VL-7B from {QWEN_MODEL_PATH} ...")
        # print: 加载时输出一行提示——因为加载需要十几秒，用户需要知道在干什么

        # 加载模型本体
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN_MODEL_PATH,
            torch_dtype=torch.float16,   # FP16 半精度：省一半显存，速度更快，精度损失可忽略
            device_map="auto",           # 自动分配到 GPU（3090），如果显存不够会部分放 CPU
        )

        # 加载处理器（图片预处理 + 分词器）
        self.processor = AutoProcessor.from_pretrained(QWEN_MODEL_PATH)

        self._loaded = True
        print(f"[VLM] Model loaded successfully.")

    # ============================================================
    # analyze_water_level — 水位变化检测（原有功能）
    # ============================================================
    def analyze_water_level(
        self,
        current_image_path: str,
        previous_image_path: str,
    ) -> ChangeDetectionResult:
        """
        分析两张无人机图像的水位变化。

        工作流程：
          1. 用 PIL 加载两张图片
          2. 构建水位分析专用 prompt（告诉 VLM"你是水文专家"）
          3. 图片转 base64，组装多模态 messages
          4. 调 Qwen-VL 生成 JSON 输出
          5. 解析 JSON → ChangeDetectionResult

        Args:
            current_image_path: 当前图像的本地路径
            previous_image_path: 10 分钟前图像的路径

        Returns:
            ChangeDetectionResult: 结构化分析结果
        """
        # 确保模型已加载
        self._ensure_loaded()

        from PIL import Image
        # PIL (Pillow): Python 图像处理库，安装方式 pip install pillow
        # 这里延迟导入——只有真正需要看图时才需要 PIL

        # 1. 加载两张图片
        current_img = Image.open(current_image_path).convert("RGB")
        previous_img = Image.open(previous_image_path).convert("RGB")
        # .convert("RGB"): 统一转成 RGB 三通道
        # 无人机图可能是 RGBA（带透明通道），VLM 需要 RGB

        # 2. 构建水位分析专用系统 prompt
        system_prompt = (
            "你是一个水利工程遥感专家，专门分析无人机拍摄的鄱阳湖大坝水位图像。"
            "你的任务是："
            "1. 识别当前图像和先前图像中的水位标记点位置"
            "2. 估算水位的变化幅度和方向"
            "3. 检测两张图之间的变化区域（如新增渗水点、植被变化等）"
            "4. 严格按 JSON 格式输出，不要输出任何 JSON 之外的内容"
        )
        # 面试考点：为什么 system prompt 要写这么详细？
        #   答：这是 Prompt Engineering 的核心——给模型足够的角色约束和输出格式约束。
        #       "你是XX专家" = 角色扮演，让模型在该领域更专业
        #       "严格按 JSON 格式输出" = 避免模型在 JSON 外废话
        #       "不要输出任何 JSON 之外的内容" = 防止 Markdown 包装（```json...```）

        # 3. 构建用户消息
        user_message = (
            "请分析这两张无人机图像。第一张是 10 分钟前拍摄的，第二张是当前拍摄的。"
            "重点关注：水位线位置、水位变化方向（上涨/下降）、是否有新的变化区域。"
        )

        # 4. 组装多模态 messages
        messages = self._build_messages(
            system_prompt,
            user_message,
            [previous_img, current_img],  # 顺序：先旧图，后新图
        )

        # 5. 调用 VLM 推理
        raw_output = self._generate(messages)

        # 6. 解析 JSON → ChangeDetectionResult
        result = _parse_water_level_response(raw_output)
        return result

    # ============================================================
    # analyze_dam_safety — 大坝安全检测（v2.0 新增 — 方向 A）
    # ============================================================
    def analyze_dam_safety(
        self,
        image_path: str,
    ) -> DamSafetyResult:
        """
        分析单张无人机图像中的大坝结构安全。

        工作流程：
          1. 加载图片
          2. 构建坝体安全分析专用 prompt
          3. 图片转 base64，组装多模态 messages
          4. 调 Qwen-VL 生成 JSON 输出
          5. 解析 JSON → DamSafetyResult

        面试考点：为什么坝体分析和水位分析是两个独立方法？
          答：职责分离。水位分析需要两张图对比（时序），需要两个图片输入；
              坝体分析只需要一张图（空间），只需要一个图片输入。
              prompt 不同、输出 Schema 不同、调用场景不同。
              分开后可以独立调用、独立测试、独立优化。

        Args:
            image_path: 大坝图像的本地路径

        Returns:
            DamSafetyResult: 结构化分析结果
        """
        self._ensure_loaded()

        from PIL import Image

        # 1. 加载图片
        dam_img = Image.open(image_path).convert("RGB")

        # 2. 构建坝体安全专用系统 prompt
        # 面试考点：这个 prompt 比水位检测的更长、更具体——为什么？
        #   答：坝体异常检测是更专业、更细微的任务。
        #       水位线是明显的视觉特征（水陆交界线），坝体裂缝可能很细、管涌可能是
        #       微小的颜色差异。需要更详细的指令来指导 VLM 关注正确的特征。
        system_prompt = (
            "你是一个大坝安全检测专家，专门分析无人机拍摄的大坝结构图像。"
            "你的任务是仔细检查大坝坝体是否存在以下异常："
            ""
            "1. **裂缝（crack）**：坝体表面是否有线性或不规则的裂痕？"
            "   注意区分真实裂缝和光影边缘、施工缝（施工缝通常笔直规则，裂缝通常不规则）。"
            ""
            "2. **管涌/渗水（seepage）**：坝体下游坡面是否有湿润区域、颜色加深、"
            "   或明显的水流痕迹？管涌是大坝最危险的信号之一，即使微小异常也要标记。"
            ""
            "3. **形变/位移（deformation）**：坝体轮廓是否有凹陷、隆起、"
            "   或与预期形状不一致的地方？对比坝顶线和坝坡线的平滑度。"
            ""
            "4. **植被异常（vegetation_change）**：坝坡植被是否有局部枯死、"
            "   异常茂盛、或颜色突变？这可能是管涌的前兆（土壤含水率突变）。"
            ""
            "输出要求："
            "- 严格按 JSON 格式输出，不要输出任何 JSON 之外的内容"
            "- 对于每个异常区域，给出 anomaly_type、confidence（0.0-1.0）、"
            "  description（自然语言描述）、severity（low/medium/high/critical）"
            "- 如果没发现异常，anomalies 为空列表 []"
            "- dam_condition 必须是 normal/attention/concerning/dangerous 之一"
        )

        # 3. 用户消息
        user_message = (
            "请仔细分析这张大坝无人机图像，检查是否存在结构异常。"
            "宁可多报（把疑似异常也列出来），不要漏报。"
        )
        # "宁可多报不漏报" — 防汛场景的核心原则
        # 面试考点：为什么宁可误报也不漏报？
        #   答：误报的代价是多派一个人去现场确认（几十块钱人工成本），
        #       漏报的代价是大坝溃决（几十万人受灾）。代价完全不对等。
        #       这和医学 AI 的"敏感性优先于特异性"是同一原则。

        # 4. 组装多模态 messages（只有一张图）
        messages = self._build_messages(
            system_prompt,
            user_message,
            [dam_img],  # 单张图
        )

        # 5. 调用 VLM 推理
        raw_output = self._generate(messages)

        # 6. 解析 JSON → DamSafetyResult
        result = _parse_dam_safety_response(raw_output)
        return result

    # ============================================================
    # _build_messages — 构建多模态消息（图片 + 文字）
    # ============================================================
    def _build_messages(
        self,
        system_prompt: str,
        user_message: str,
        images: list,
    ) -> list[dict]:
        """
        构建 Qwen-VL 的多模态输入消息。

        面试考点：为什么 content 是列表而不是字符串？
          答：多模态模型需要同时接收文本和图片。
              content 是列表时，每项可以是 {"type": "text", "text": "..."}
              或 {"type": "image", "image": "..."}。
              纯文本模型（如 DeepSeek V4）的 content 是纯字符串。

        Args:
            system_prompt: 系统指令（角色设定 + 任务描述）
            user_message: 用户消息（具体分析请求）
            images: PIL Image 对象列表

        Returns:
            list[dict]: Qwen-VL 格式的消息列表
        """
        import base64
        from io import BytesIO
        # base64: 把二进制数据转成 ASCII 字符串
        # BytesIO: 内存中的"伪文件"对象

        # 1. 把 PIL 图片转成 base64 字符串
        image_contents = []
        for i, img in enumerate(images):
            buffer = BytesIO()
            # BytesIO: 创建一个内存缓冲区，行为类似文件对象
            img.save(buffer, format="JPEG")
            # 把 PIL 图片保存到内存缓冲区（JPEG 格式）
            buffer.seek(0)
            # 把指针移到开头——和磁带倒带一个道理
            # 不 seek(0) 的话后续 read() 读不到东西

            b64_str = base64.b64encode(buffer.read()).decode("utf-8")
            # base64.b64encode(): 二进制 → base64
            # .decode("utf-8"): bytes → str
            # 最终 b64_str 形如 "/9j/4AAQSkZJRgABAQA..."

            image_contents.append({
                "type": "image",
                "image": f"data:image/jpeg;base64,{b64_str}",
                # data:image/jpeg;base64, 是 Data URL 前缀
                # Qwen-VL 需要这个前缀来识别图片格式
            })

        # 2. 组装消息
        messages = [
            {
                "role": "system",
                "content": system_prompt,
                # system 消息是纯文本——设定角色和行为约束
            },
            {
                "role": "user",
                "content": [
                    # 先放文字
                    {"type": "text", "text": user_message},
                    # 再放图片（按传入顺序排列）
                    *image_contents,
                    # * 是 Python 的解包运算符：把列表展开成独立元素
                    # 如果 image_contents 有 2 个元素，*image_contents 的效果等于
                    # {"type": "image", ...}, {"type": "image", ...}
                ],
            },
        ]
        return messages

    # ============================================================
    # _generate — 调用 Qwen-VL 模型生成
    # ============================================================
    def _generate(self, messages: list[dict]) -> str:
        """
        调用 Qwen-VL 模型生成输出文本。

        Args:
            messages: 多模态消息列表

        Returns:
            str: 模型生成的原始文本（可能是 JSON 字符串）
        """
        import torch

        # 1. 用 processor 把 messages 转成模型输入格式
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,           # 转成 token ID
            add_generation_prompt=True,  # 添加生成提示符（告诉模型"该你说话了"）
            return_dict=True,        # 返回字典而不是张量元组
            return_tensors="pt",     # pt = PyTorch 张量
        )
        # apply_chat_template: Qwen 的 chat template，自动格式化 messages
        # 面试考点：为什么不手动拼接 prompt 字符串？
        #   答：Qwen 的 chat template 包含了特定的特殊 token（如 <|im_start|>），
        #       手动拼接容易漏掉或搞错顺序。auto template 保证格式正确。

        # 2. 把 inputs 移到 GPU
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        # 字典推导式：遍历 inputs 字典，每个 value 调 .to("cuda") 移到 GPU
        # 等价于：
        #   for k, v in inputs.items():
        #       inputs[k] = v.to("cuda")

        # 3. 模型生成
        with torch.no_grad():
            # torch.no_grad(): 禁用梯度计算——推理时不需要梯度，省显存
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                # max_new_tokens: 最多生成 1024 个 token
                # 水位分析和坝体分析都不需要太长的输出
                temperature=0.1,
                # temperature=0.1: 低温 → 输出更确定、更稳定
                # 防汛场景需要确定性的回答，不是创意写作
                do_sample=True,
                # 即使低温也开启采样——temperature=0 的贪婪解码可能导致重复
            )

        # 4. 解码生成的 token
        # 去掉输入部分（generated_ids 包含输入+输出），只保留模型新生成的 token
        input_len = inputs["input_ids"].shape[1]
        generated_ids_trimmed = generated_ids[:, input_len:]

        # 用 processor 把 token ID 转回文本
        raw_output = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,     # 跳过 <|end|> 等特殊标记
        )[0]                              # 取第一个（唯一一个）结果

        return raw_output


# ============================================================
# _parse_water_level_response — 解析水位检测响应
# ============================================================
def _parse_water_level_response(raw: str) -> ChangeDetectionResult:
    """
    解析 VLM 返回的 JSON 文本 → ChangeDetectionResult。

    容错策略（Graceful Degradation）：
      1. strip() 去首尾空白
      2. 检查并移除 Markdown 代码块包装（```json / ```）
      3. json.loads() 转字典
      4. ChangeDetectionResult(**dict) 做 Pydantic 校验
      5. 任何一步失败 → 降级返回（原始文本 + low 置信度）

    面试考点：为什么解析失败不崩溃而是降级？
      答：在 Agent 系统里这叫"优雅降级"（Graceful Degradation）。
          一次解析失败不能导致整个防汛分析流程中断。
          降级后下游 Node（如 assess_risk）看到 confidence="low"，
          会自行降低该证据的权重。
    """
    raw = raw.strip()

    # 移除 Markdown 代码块包装（VLM 有时会多此一举）
    if raw.startswith("```json"):
        raw = raw[7:]
    if raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()

    try:
        data = json.loads(raw)
        return ChangeDetectionResult(**data)
    except (json.JSONDecodeError, Exception):
        return ChangeDetectionResult(
            overall_assessment=raw,
            confidence="low",
        )


# ============================================================
# _parse_dam_safety_response — 解析坝体安全检测响应（v2.0 新增）
# ============================================================
def _parse_dam_safety_response(raw: str) -> DamSafetyResult:
    """
    解析 VLM 返回的大坝安全 JSON → DamSafetyResult。

    和 _parse_water_level_response 使用相同的容错策略。
    独立一个函数是因为返回类型不同（DamSafetyResult vs ChangeDetectionResult）。
    """
    raw = raw.strip()

    if raw.startswith("```json"):
        raw = raw[7:]
    if raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()

    try:
        data = json.loads(raw)
        return DamSafetyResult(**data)
    except (json.JSONDecodeError, Exception):
        return DamSafetyResult(
            dam_condition="concerning",
            confidence="low",
        )


# ============================================================
# 单例 + 工厂函数
# ============================================================
# 面试考点：为什么用单例？
#   答：Qwen-VL 模型加载一次需要 10-15 秒、14GB 显存。
#       每个请求都重新加载 = 又慢又浪费。
#       模块级单例保证整个应用只有一份模型副本。

_vlm_client: QwenVLMClient | None = None
# QwenVLMClient | None: Python 3.10+ 联合类型，等价于 Optional[QwenVLMClient]


def get_vlm_client() -> QwenVLMClient:
    """
    获取 VLM 客户端单例。

    面试考点：工厂函数 vs 直接 new QwenVLMClient()
      答：工厂函数可以做到：
          - 单例管理（全局共享）
          - 延迟初始化（首次调用才加载模型）
          - 未来扩展（比如加缓存、加多后端切换）
    """
    global _vlm_client
    if _vlm_client is None:
        _vlm_client = QwenVLMClient()
    return _vlm_client
