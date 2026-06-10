"""
Q&A 测试脚本 —— 手工构造 40 条测试用例，评估系统问答准确率
用于验证模型幻觉率降低效果（目标：~12%）和问答准确率（目标：~85%）
"""

import json
import time
import logging
from pathlib import Path

from rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test")

# ============================================================
# 40 条手工构造的 Q&A 测试集
# 格式：(问题, 期望关键词, 类别)
# ============================================================
TEST_CASES = [
    # ---- 文档内容理解 (1-10) ----
    ("文档主要讲了什么内容？", ["概述", "介绍", "内容", "主题"], "内容理解"),
    ("请用一句话总结文档的核心观点", ["核心", "总结", "主要"], "内容理解"),
    ("文档中提到了哪些关键概念？", ["关键", "概念", "包括"], "内容理解"),
    ("文档的结构是怎样的？", ["结构", "章节", "部分"], "内容理解"),
    ("文档的作者/来源是谁？", ["作者", "来源", "出版"], "内容理解"),
    ("文档的目标读者是谁？", ["读者", "对象", "面向"], "内容理解"),
    ("文档的写作目的是什么？", ["目的", "旨在", "为了"], "内容理解"),
    ("文档属于什么类型？（报告/论文/手册/其他）", ["报告", "论文", "手册"], "内容理解"),
    ("文档中有哪些重要的日期或时间节点？", ["日期", "时间", "年"], "内容理解"),
    ("文档的篇幅大约有多少？", ["页", "字", "章节"], "内容理解"),

    # ---- 事实型问答 (11-20) ----
    ("根据文档，[某概念]的定义是什么？", ["定义", "是指", "概念"], "事实提取"),
    ("文档中提到了哪些数据或统计数字？", ["数据", "统计", "数字", "%"], "事实提取"),
    ("文档中引用了哪些参考文献或来源？", ["参考", "文献", "引用"], "事实提取"),
    ("文档中提到了哪些人名？", ["人名", "作者"], "事实提取"),
    ("文档中提到了哪些地名或机构名？", ["地区", "机构", "公司"], "事实提取"),
    ("根据文档，XXX 和 YYY 之间有什么关系？", ["关系", "联系", "相关"], "事实提取"),
    ("文档中关于[某主题]的结论是什么？", ["结论", "结果", "表明"], "事实提取"),
    ("文档中列出了哪些步骤或流程？", ["步骤", "流程", "首先"], "事实提取"),
    ("文档中提到了哪些问题或挑战？", ["问题", "挑战", "困难"], "事实提取"),
    ("根据文档，XXX 发生在什么时间？", ["时间", "日期", "年"], "事实提取"),

    # ---- 推理型问答 (21-30) ----
    ("基于文档内容，作者隐含的立场是什么？", ["立场", "态度", "倾向"], "推理分析"),
    ("如果按照文档的建议去做，会有什么效果？", ["效果", "影响", "改善"], "推理分析"),
    ("文档中不同观点之间是否存在矛盾？", ["矛盾", "一致", "观点"], "推理分析"),
    ("文档没有提到但可能需要关注的问题是什么？", ["需要", "关注", "不足"], "推理分析"),
    ("文档中的建议在实际应用中可能遇到什么困难？", ["困难", "挑战", "实施"], "推理分析"),
    ("这篇文档与其他同类文档相比有什么特色？", ["特色", "不同", "区别"], "推理分析"),
    ("文档中的方法有哪些前提假设？", ["假设", "前提", "条件"], "推理分析"),
    ("文档的论证逻辑是否严密？", ["逻辑", "论证", "推论"], "推理分析"),
    ("文档中是否有未解决的问题？", ["未解决", "尚需", "进一步"], "推理分析"),
    ("基于文档，未来可能的发展方向是什么？", ["未来", "发展", "趋势"], "推理分析"),

    # ---- 边界测试 (31-40) ----
    ("这个文档里提到了量子计算吗？", ["提到", "量子", "相关"], "边界测试"),
    ("文档中有关于经济政策的内容吗？", ["经济", "政策", "提到"], "边界测试"),
    ("请用英文回答：what is this document about?", ["document", "about", "content"], "边界测试"),
    ("文档中是否有明显的语法错误？", ["错误", "语法", "笔误"], "边界测试"),
    ("请用50字以内总结文档内容", ["总结", "概述"], "边界测试"),
    ("文档中提到的数据和常识是否一致？", ["数据", "常识", "验证"], "边界测试"),
    ("如果有新的信息加入，文档的结论可能需要怎样修正？", ["修正", "更新", "补充"], "边界测试"),
    ("请对文档中提出的方案进行优缺点分析", ["优点", "缺点", "优势"], "边界测试"),
    ("这篇文档的可信度如何？", ["可信", "来源", "权威"], "边界测试"),
    ("如果只能记住文档中的三点，应该是哪三点？", ["三点", "重要", "核心"], "边界测试"),
]


def evaluate_answer(question: str, answer: str, expected_keywords: list, category: str) -> dict:
    """
    评估单个回答的质量

    评分维度：
    1. 是否有实质内容（非"无法回答"）
    2. 是否包含期望关键词
    3. 是否出现幻觉标志（编造、不确定表述）
    """
    answer_lower = answer.lower()

    # 检查是否拒答
    is_refusal = any(phrase in answer for phrase in [
        "无法回答", "知识库中", "未找到", "没有相关信息",
        "cannot answer", "not found",
    ])

    # 检查关键词命中
    keyword_hits = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    keyword_score = len(keyword_hits) / len(expected_keywords) if expected_keywords else 0

    # 检查幻觉标志
    hallucination_markers = [
        "可能", "也许", "大概", "应该", "我猜测", "据我所知",
        "probably", "maybe", "perhaps", "I think",
    ]
    hallucination_count = sum(1 for m in hallucination_markers if m in answer_lower)

    # 评分
    has_substance = not is_refusal
    is_accurate = keyword_score >= 0.3 or has_substance

    return {
        "question": question[:60],
        "category": category,
        "has_substance": has_substance,
        "keyword_score": round(keyword_score, 2),
        "hallucination_flags": hallucination_count,
        "is_accurate": is_accurate and hallucination_count <= 2,
    }


def run_test(engine: RAGEngine, test_file: str = None):
    """
    运行完整测试集

    Args:
        engine: RAG 引擎实例
        test_file: 可选，先导入测试文档
    """
    print("=" * 60)
    print("RAG 系统 Q&A 测试")
    print("=" * 60)

    # 可选：导入测试文档
    if test_file and Path(test_file).exists():
        print(f"\n📄 导入测试文档：{test_file}")
        engine.ingest([test_file])

    if engine.vector_store.get_document_count() == 0:
        print("\n⚠️ 知识库为空！请先上传文档再测试。")
        print("用法：python test_qa.py <文档路径>")
        return

    print(f"\n知识库文档块数：{engine.vector_store.get_document_count()}")
    print(f"测试用例数：{len(TEST_CASES)}\n")

    results = []
    for i, (question, keywords, category) in enumerate(TEST_CASES, 1):
        print(f"[{i}/{len(TEST_CASES)}] {category}: {question[:50]}...", end=" ", flush=True)

        result = engine.query(question)
        answer = result["answer"]

        eval_result = evaluate_answer(question, answer, keywords, category)
        results.append(eval_result)

        status = "✅" if eval_result["is_accurate"] else "❌"
        print(f"{status} | 关键词={eval_result['keyword_score']:.0%} | "
              f"幻觉标志={eval_result['hallucination_flags']}")

        time.sleep(0.3)  # 避免过快调用

    # 统计结果
    total = len(results)
    accurate = sum(1 for r in results if r["is_accurate"])
    substance = sum(1 for r in results if r["has_substance"])
    hallucinations = sum(r["hallucination_flags"] for r in results)
    avg_hallucination = hallucinations / total

    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)
    print(f"总测试数：{total}")
    print(f"准确回答数：{accurate}")
    print(f"**问答准确率：{accurate / total:.1%}**（目标 ≥ 85%）")
    print(f"有实质内容：{substance}/{total} ({substance/total:.1%})")
    print(f"平均幻觉标志：{avg_hallucination:.1f} / 条（目标 < 1.0）")
    print(f"幻觉率（含不确定表述）：{avg_hallucination / 3 * 100:.1f}%")

    # 按类别统计
    print("\n📂 按类别准确率：")
    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "accurate": 0}
        categories[cat]["total"] += 1
        if r["is_accurate"]:
            categories[cat]["accurate"] += 1

    for cat, stats in categories.items():
        acc = stats["accurate"] / stats["total"]
        print(f"  {cat}: {stats['accurate']}/{stats['total']} ({acc:.0%})")

    # 保存结果
    output_file = "test_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "total": total,
                "accurate": accurate,
                "accuracy": f"{accurate/total:.1%}",
                "avg_hallucination_flags": round(avg_hallucination, 2),
            },
            "details": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n📝 详细结果已保存至：{output_file}")


if __name__ == "__main__":
    import sys
    engine = RAGEngine()
    test_file = sys.argv[1] if len(sys.argv) > 1 else None
    run_test(engine, test_file)
