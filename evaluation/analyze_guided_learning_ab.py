"""Produce a descriptive audit from persisted calls, including negative cases."""
import argparse
import json
from pathlib import Path
import random
import statistics

from run_guided_learning_ab import TOPICS, ROOT, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT/"evaluation/private_runs/guided_ab_v2_20261202")
    parser.add_argument("--report", type=Path, default=ROOT/"evaluation/GUIDED_LEARNING_AB_RESULTS_20261202.md")
    args = parser.parse_args()
    summary = summarize(args.run)
    rows = json.loads((args.run/"scored_sessions.json").read_text(encoding="utf-8"))
    calls = [json.loads(p.read_text(encoding="utf-8")) for p in args.run.glob("*/*.json")
             if p.name != "result.json" and not p.name.endswith("_raw.json")]
    usage = {k: sum(c.get("usage", {}).get(k, 0) or 0 for c in calls)
             for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    failures_path = args.run / "failures.json"
    failures = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else []
    raw_calls = [json.loads(p.read_text(encoding="utf-8")) for p in args.run.glob("*/*_raw.json")]
    all_usage = {k: sum(c.get("usage", {}).get(k, 0) or 0 for c in raw_calls)
                 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    lines = ["# 分步学习模拟实验结果（2026-12-02）", "",
             "## 结论与范围", "",
             "本轮是固定材料上的模拟展示机制实验，不是真人A/B，也不是完整网页或MCP端到端测试。",
             "A一次展示讲解、题目与答案；B先练习，作答后展示相同答案与反馈。",
             "主要结果为9个情境判断命题得分，属于受限迁移代理。",
             f"已完成 {len(rows)}/72 次教学条件会话，{len(rows)//2}/36 个配对。",
             f"失败配对：{json.dumps(failures, ensure_ascii=False)}；表格仅统计完整配对，不补值。",
             f"持久化成功调用 {len(calls)} 次；模型：{json.loads((args.run/'manifest.json').read_text(encoding='utf-8'))['model']}。",
             f"Token用量：{json.dumps(usage)}。", "",
             f"包括无效输出在内共保存{len(raw_calls)}次响应，Token用量：{json.dumps(all_usage)}。", "",
             "## 条件汇总", "", "| 指标 | A直接展示 | B先练后反馈 |", "|---|---:|---:|"]
    for name, label in [("n","条件会话数"),("pre","前测 /9"),("baseline","无教学后测 /9"),
                        ("post","教学后测 /9"),("gain","后测减前测 /9"),("burden","模拟信息负担 /5，低为轻"),
                        ("learning_seconds","学习阶段模型等待秒数，非学习时间"),("initial_chars","首轮展示字数"),
                        ("ceiling_rate","后测满分比例")]:
        a, b = (summary["conditions"][c][name] for c in ("A", "B"))
        lines.append(f"| {label} | {a:.3f} | {b:.3f} |")
    lines += ["", f"配对后测B−A均值：{summary['mean_difference']:+.3f}/9；",
              f"B高于/等于/低于A的配对数量：{summary['wins_ties_losses']}。", "",
              "## 按主题与画像", "", "| 分层 | A后测 /9 | B后测 /9 |", "|---|---:|---:|"]
    for group in ("by_topic", "by_profile"):
        for name, values in summary[group].items():
            lines.append(f"| {name} | {values['A']:.3f} | {values['B']:.3f} |")
    lines += ["", "## Bad Case：每个主题最多展示两例非满分", ""]
    for topic_id, topic in TOPICS.items():
        cases = [r for r in rows if r["topic"] == topic_id and r["post"] < 9][:2]
        if not cases:
            lines.append(f"- {topic_id}：所有教学后测满分；优先视为题目区分度不足。")
        for row in cases:
            folder = args.run/f"{topic_id}_{row['profile']}_{row['repetition']}"
            answers = json.loads((folder/(row["condition"]+"_post.json")).read_text(encoding="utf-8"))["data"]["answers"]
            order = list(range(9))
            random.Random(f"20261202:{topic_id}:{row['profile']}:{row['repetition']}").shuffle(order)
            for position, index in enumerate(order):
                if answers[position] != topic["key"][index]:
                    lines.append(f"- {folder.name}/{row['condition']}：命题“{topic['post'][index]}”；"
                                 f"答案={answers[position]}，标准={topic['key'][index]}。")
            lines.append(f"  模拟负担反馈：{row['burden_reason']}")
    lines += ["", "## 产品裁决与下一轮", "",
              "1. 无教学基线与教学后测接近满分，不能据此宣称真实学习增益或分步教学的稳定优势。",
              "   前后测是未做等值校准的不同题本；即使后测减前测为正，无教学后测同样满分时也不能归因于教学。",
              "2. 画像提示不能可靠控制模型先验知识；换画像不等于获得不同基础的真实学生。",
              "3. 模拟信息负担是模型自评，受提示、长度与交互顺序影响，不能写为真人认知负荷降低。",
              "   首轮字数减少是隐藏答案带来的设计结果，不是独立学习效果。模型耗时也受服务波动影响。",
              "4. 保留默认隐藏练习答案这一明确产品要求；其教学收益仍待验证。",
              "5. 下一轮另建更难开放式推理、反例和错误诊断题，邀请独立人工审题；本轮结果保持冻结。",
              "6. 后续招募5–10名真实学生进行形成性可用性测试，记录脑力投入、任务完成与理解困难，"
              "小样本结果仍不宣称总体因果效果。", "",
              "## 证据与复现", "",
              f"有效运行原始记录保存在 {args.run.as_posix()}。",
              "首轮guided_ab_20261202因打乱命题顺序导致指代不完整，已标为无效试运行；不合并计分。",
              "修订后为每个后测命题显式补充场景定义，两条件和无教学基线同样处理，完整重跑。",
              "运行清单manifest.json冻结画像/题目/答案键；脚本按提示哈希断点恢复。",
              "协议、评分代码及本报告公开，原始调用记录默认不提交。",
              "重复种子只决定题目和执行顺序，未控制供应商采样随机性。",
              "错误纠正率、引用核查成功率、真人认知负荷、延迟保持率未在本轮测量。"]
    args.report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
