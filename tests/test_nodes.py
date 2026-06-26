# -*- coding: utf-8 -*-
"""
PoyangGuard - 单元测试
=============================================================================

测试文件负责验证代码逻辑是否正确，是面试中会被重点考察的环节。

核心概念：为什么写测试？
  1. 防止改 A 模块把 B 模块搞炸（回归测试）
  2. 文档作用——看测试就知道函数应该怎么用
  3. 重构时的安全网——测试全绿说明没搞坏

面试考点：你的项目有测试吗？
  问：你写测试了吗？
  答：写了。因为 Agent 是多模块协同的系统，每个 Node 单独测试
      能快速定位问题。而且我主要测试"核心逻辑函数"（如水位数字解析），
      集成测试（端到端跑一遍）因为需要 GPU + API key 放在手动验证阶段。
  
  面试官可能追问：为什么不用 pytest？
  答：当前测试规模小，用 assert 足够。后续扩展会用 pytest + 
      pytest-cov 做覆盖率统计，用 pytest-mock 做 VLM/LLM 的 mock。
"""
import sys
sys.path.insert(0, r"D:\Projects\PoyangGuard")
# sys.path.insert(0, ...): 把项目根目录插入 Python 搜索路径的最前面
# 这样 import agent.nodes 才能找到项目里的代码
# 第 0 个位置（最前面）= 优先使用本地代码而不是 pip 安装的同名包

from agent.nodes import (
    _parse_water_level_number,
    # _parse_water_level_number: 从文本中提取水位数字
    # 函数的逻辑是正则匹配，不依赖 GPU/API，适合单元测试
)
from agent.state import PoyangGuardState, create_initial_state, ChangeRegion


# ============================================================
# 测试 _parse_water_level_number — 水位数字解析
# ============================================================
def test_parse_water_level_normal():
    """
    正常输入："3.2m" → 应该返回 3.2
    面试考点：为什么先测正常情况？
      答：测试顺序应该从"快乐路径"开始，保证基本功能是对的，
          再测各种边界和异常。这叫"先正后反"。
    """
    assert _parse_water_level_number("3.2m") == 3.2
    # assert: Python 内置的断言
    # 条件为 True → 静默通过；条件为 False → 抛出 AssertionError


def test_parse_water_level_chinese():
    """
    带中文文本："约 3.2 米 → 应该返回 3.2
    VLM 可能输出中文描述，需要能从中提取数字
    """
    assert _parse_water_level_number("约 3.2 米") == 3.2


def test_parse_water_level_with_space():
    """
    数字和单位之间有空格："3.2 m" → 应该返回 3.2
    正则表达式用了s* 匹配零或多个空白，要验证这个逻辑（s表示空白字符）
    """
    assert _parse_water_level_number("3.2 m") == 3.2


def test_parse_water_level_uppercase_m():
    """
    大写 M："3.2M" → 应该返回 3.2
    正则表达式用了 [mM] 匹配大小写
    """
    assert _parse_water_level_number("3.2M") == 3.2


def test_parse_water_level_none_text():
    """
    输入 None → 应该返回 None，不能崩溃
    这是 _parse_water_level_number 第一行 if not text 的测试
    """
    assert _parse_water_level_number(None) is None


def test_parse_water_level_empty_string():
    """
    输入空字符串 → 应该返回 None
    空字符串在 Python 中 also 被视为 falsy
    """
    assert _parse_water_level_number("") is None


def test_parse_water_level_no_number():
    """
    输入不含数字的文本 → 应该返回 None
    如 VLM 说"无明显变化"，正则匹配不到数字
    """
    assert _parse_water_level_number("无明显变化") is None


# ============================================================
# 测试 State 创建
# ============================================================
def test_create_initial_state():
    """
    create_initial_state() 创建的 State 应该：
      1. 输入层有值（我们传的路径）
      2. 其他层全为 None 或空列表
    """
    state = create_initial_state(
        current_image_path="test/current.jpg",
        previous_image_path="test/previous.jpg",
    )

    # 输入层 — 必须有值
    assert state["current_image_path"] == "test/current.jpg"
    assert state["previous_image_path"] == "test/previous.jpg"

    # 感知层 — 必须是 None
    assert state["current_water_level"] is None
    assert state["previous_water_level"] is None
    assert state["water_level_change"] is None
    assert state["change_regions"] == []
    # change_regions 用 [] 而不是 None：方便调用方直接 for r in regions

    # 外部数据层 — 必须是 None
    assert state["weather_forecast"] is None
    assert state["upstream_rainfall"] is None
    assert state["historical_cases"] == []

    # 推理层 — 必须是 None
    assert state["risk_level"] is None
    assert state["risk_reasoning"] is None

    # 对话层 — 必须是空列表
    assert state["messages"] == []

    # 输出层 — 必须是 None
    assert state["report"] is None
    assert state["alert_decision"] is None


def test_state_is_typed_dict():
    """
    PoyangGuardState 实例应该可以用字典的方式访问。
    TypedDict 本质就是 dict，不存在额外的实例化开销。
    """
    state = create_initial_state("a.jpg", "b.jpg")
    assert isinstance(state, dict)
    # isinstance: 检查对象是不是某种类型
    # TypedDict 的子类实例也是 dict 的实例


# ============================================================
# 运行所有测试
# ============================================================
if __name__ == "__main__":
    # 手动运行每个测试函数，统计通过/失败
    tests = [
        test_parse_water_level_normal,
        test_parse_water_level_chinese,
        test_parse_water_level_with_space,
        test_parse_water_level_uppercase_m,
        test_parse_water_level_none_text,
        test_parse_water_level_empty_string,
        test_parse_water_level_no_number,
        test_create_initial_state,
        test_state_is_typed_dict,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            print(f"  ✓ {test.__name__}")
            # test.__name__: 函数的名字（字符串）
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {test.__name__} — FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {test.__name__} — ERROR: {e}")
            failed += 1

    print(f"\n{'='*40}")
    print(f"  通过: {passed} / {len(tests)}")
    print(f"  失败: {failed} / {len(tests)}")
    print(f"{'='*40}")

    # 如果有失败的测试，以非零退出码结束（CI/CD 中会被识别为失败）
    if failed > 0:
        sys.exit(1)
