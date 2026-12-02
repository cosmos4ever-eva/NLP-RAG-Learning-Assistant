"""Frozen presentation experiment, not a human efficacy or live MCP test."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

from run_synthetic_student_pilot import post_model, extract_json, MODEL

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "low": "基础薄弱，只熟悉少量术语，易混淆上下位关系；如实表达不确定，不故意答错。",
    "mid": "中等基础，了解定义但迁移不稳定；愿意逐步推理，不刻意扮演错误。",
    "high": "基础较高，理解基本概念并主动检查推理和边界条件。",
    "skim": "快速浏览，只注意显眼结论，容易略过限定条件；不要刻意答错。",
}

# Each block has three scenarios with three independently scored propositions.
# Every position contributes 0 or 1: three scenarios x 3 = 9 points.
TOPICS = {
 "word2vec": {
  "query": "Word2Vec CBOW Skip-gram",
  "lesson": "Word2Vec是一类词向量学习方法，CBOW和Skip-gram是其中的训练架构。CBOW利用窗口内上下文预测中心词，Skip-gram利用中心词预测上下文。经典CBOW聚合上下文词向量，不能完整保留上下文顺序。两种架构均学习词向量，不直接等同于文档分类任务。",
  "practice": ["给定左右邻词预测空缺词属于哪种架构？", "CBOW与Skip-gram是Word2Vec的组成架构还是同义词？说明理由。"],
  "feedback": "第一题是CBOW：上下文预测中心词。第二题是组成架构，不是同义词；两者预测方向不同。",
  "pre": ["利用邻词预测目标词属于CBOW。", "CBOW用中心词预测邻词。", "Word2Vec只包含CBOW。", "Skip-gram可用中心词预测邻词。", "CBOW与Skip-gram可以用于学习词向量。", "Word2Vec必然输出文档类别。", "经典CBOW聚合上下文时不完整保留词序。", "交换上下文顺序必然使经典CBOW聚合表示不同。", "CBOW是Word2Vec体系中的训练架构。"],
  "post": ["系统甲读取‘今天、天气’等邻词预测被遮住的中心词，符合CBOW方向。", "系统甲必然是在执行Skip-gram方向。", "系统甲属于Word2Vec就说明它只有这一种训练架构可选。", "系统乙从‘河流’预测其附近常见词，符合Skip-gram方向。", "系统乙训练过程中可以学习词向量。", "系统乙预测附近词就等于直接预测整篇文章的主题标签。", "系统丙把窗口词向量做无序平均，交换这些词的顺序不会改变该平均结果。", "系统丙的无序平均可以完整编码原词序。", "系统甲与系统乙可以是同一方法体系下的不同训练架构。"],
  "key": [True, False, False, True, True, False, True, False, True],
 },
 "morphology": {
  "query": "词干提取 词形还原 stemming lemmatization",
  "lesson": "词干提取通常基于规则删除词缀，产物不一定是词典中的合法词。词形还原利用词典和形态分析，可能结合词性或上下文，恢复词元。两者均用于归一化，不能保证在任何任务上提高效果；过度合并不同词义可能丢失信息。只凭规则截去后缀不等于完成词形还原。",
  "practice": ["工具切掉词尾后得到非词典词，能据此断言它不是词干提取吗？", "为何同一表面词形有时需要结合词性才能还原？"],
  "feedback": "不能：词干提取允许非词典产物。词性会影响形态解释和对应词元，所以词形还原可能需要词性或上下文。",
  "pre": ["词干提取产物可能不是合法词。", "所有词干提取都会查词典恢复词元。", "删除后缀一定等于词形还原。", "词形还原可以结合词性。", "词形还原目标通常是词元。", "词形还原永远不依赖语境信息。", "归一化可能丢失信息。", "两种归一化方法在所有任务中都必然提高精度。", "可根据任务在两种方法间作选择。"],
  "post": ["工具甲把多个带后缀词切成同一非词典字符串，这仍可能是词干提取。", "工具甲产生非词典字符串就证明它不可能是词干提取。", "工具甲不查词典只剪后缀，足以证明它完成了词形还原。", "工具乙先判断词性再查词典恢复原形，符合词形还原思路。", "工具乙的目标可以是合法词元。", "工具乙加入词性就说明词形还原必然与上下文无关。", "检索系统把不同含义的形式过度合并，可能损失区分信息。", "检索系统使用任一种归一化后准确率必然提高。", "可通过具体任务评测决定采用哪种归一化方式。"],
  "key": [True, False, False, True, True, False, True, False, True],
 },
 "sequence": {
  "query": "HMM Viterbi 词性标注 前向算法",
  "lesson": "词性标注是任务，HMM是可用于该任务的概率模型，Viterbi是求最可能隐藏状态序列的解码算法。Viterbi结合发射与转移概率，通过动态规划和回溯选择全局最优路径，不等同于逐位置贪心。前向算法对可能路径概率求和，Viterbi取最优路径。HMM不是实现词性标注的唯一模型。",
  "practice": ["词性标注、HMM、Viterbi分别处于任务、模型、算法哪一层？", "只选择每个位置发射概率最高的标签，是否必然等于Viterbi？"],
  "feedback": "分别是任务、模型、算法。不必然相等：Viterbi还考虑转移和整条路径，局部最大可能破坏全局最优。",
  "pre": ["词性标注是任务。", "HMM是唯一可用于词性标注的模型。", "Viterbi是提供转移概率的模型。", "Viterbi考虑状态转移。", "Viterbi可回溯隐藏状态序列。", "逐位置最大发射概率必然等于Viterbi。", "前向算法累加可能路径概率。", "Viterbi的目标是累加所有路径概率。", "任务、模型、算法属于不同概念层次。"],
  "post": ["给句中词贴词性标签属于任务层。", "采用神经网络而非HMM就不能完成词性标注。", "解码器Viterbi本身就是估计转移概率的概率模型。", "两条路径发射分相近但转移分不同，Viterbi会受转移分影响。", "通过回溯可以恢复最可能的标签序列。", "每个位置挑发射分最高标签总能找到整条最优路径。", "只有三条路径概率0.20、0.15、0.05时，前向总概率是0.40。", "上述情形Viterbi最优路径概率也是0.40。", "上述情形Viterbi最优路径概率是0.20。"],
  "key": [True, False, False, True, True, False, True, False, True],
 },
}

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def score(answers, key):
    if len(answers) != len(key) or any(type(x) not in (bool, type(None)) for x in answers):
        raise ValueError("Expected nine booleans or null, no coercion")
    return sum(type(a) is bool and a == b for a, b in zip(answers, key))

def call(folder, name, prompt, kind):
    path = folder / (name + ".json")
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["prompt_sha256"] != digest:
            raise ValueError("Resume prompt mismatch")
        return row
    start = time.monotonic()
    raw, usage = post_model(os.environ["DEEPSEEK_API_KEY"], [
        {"role": "system", "content": "你是形成性实验中的模拟学习者。仅输出JSON。画像不要求你故意答错。"},
        {"role": "user", "content": prompt}], max_tokens=1100)
    # Save raw evidence even when schema validation fails; do not selectively regenerate.
    dump(folder / (name + "_raw.json"), {"prompt": prompt, "raw": raw, "usage": usage})
    data = extract_json(raw)
    if kind == "exam":
        score(data["answers"], [False] * 9)
    elif kind == "practice":
        if len(data["answers"]) != 2 or not all(isinstance(x, str) for x in data["answers"]):
            raise ValueError("Expected two practice answers")
    else:
        if not isinstance(data["memory"], str):
            raise ValueError("Expected memory string")
        for k in ("overload", "steps", "lookup"):
            if type(data[k]) is not int or not 1 <= data[k] <= 5:
                raise ValueError("Burden must be 1-5")
        data["memory"] = data["memory"][:500]
    row = {"prompt_sha256": digest, "data": data, "usage": usage,
           "elapsed_seconds": time.monotonic()-start}
    dump(path, row)
    return row

def exam_prompt(profile, statements, memory=""):
    return (f"画像：{profile}\n独立闭卷测试。学习记录：{memory or '无教学记录'}\n"
            "判断以下九个命题，只输出{\"answers\":[true,false,null,...]}，顺序对应；"
            "无法判断填null。不得访问原讲解或参考答案。\n" + json.dumps(statements, ensure_ascii=False))

def run_pair(run_dir, topic_id, profile_id, repetition):
    topic = TOPICS[topic_id]
    folder = run_dir / f"{topic_id}_{profile_id}_{repetition}"
    folder.mkdir(exist_ok=True)
    profile = PROFILES[profile_id]
    # Flip proposition order, identically in the paired arms; keys never enter prompts.
    rng = random.Random(f"20261202:{topic_id}:{profile_id}:{repetition}")
    order = list(range(9)); rng.shuffle(order)
    key = [topic["key"][i] for i in order]
    # Keep scenario definitions available when individual propositions shuffle.
    context = {
        "word2vec": "场景定义：系统甲读取邻词预测被遮住的中心词；系统乙从中心词‘河流’预测附近词；系统丙对窗口词向量做无序平均。",
        "morphology": "场景定义：工具甲不查词典只剪后缀，产出非词典字符串；工具乙判断词性后查词典恢复原形；检索系统可选择归一化方法。",
        "sequence": "场景定义：概率计算题只有三条可能路径，其联合概率依次为0.20、0.15、0.05；所有‘上述情形’均指这三个值。",
    }[topic_id]
    post_items = [context + " 待判断命题：" + topic["post"][i] for i in order]
    pre = call(folder, "pre", exam_prompt(profile, [topic["pre"][i] for i in order]), "exam")
    baseline = call(folder, "baseline", exam_prompt(profile, post_items), "exam")
    conditions = ["A", "B"]; rng.shuffle(conditions)
    rows = []
    for condition in conditions:
        initial = topic["lesson"] + "\n练习：" + json.dumps(topic["practice"], ensure_ascii=False)
        if condition == "A":
            initial += "\n参考答案与反馈：" + topic["feedback"]
        practice = call(folder, condition+"_practice", f"画像：{profile}\n学习材料：{initial}\n"
                        '请作答两道练习，仅输出{"answers":["回答1","回答2"]}。', "practice")
        memory = call(folder, condition+"_memory", f"画像：{profile}\n之前看到的材料：{initial}\n"
                      f"你的作答：{json.dumps(practice['data'], ensure_ascii=False)}\n"
                      f"现在的反馈：{topic['feedback'] if condition == 'B' else '参考答案已在之前材料中给出，请回顾。'}\n"
                      "写下不超过500字的学习记录。模拟评价三项负担，1最低5最高：信息过多overload、"
                      "步骤难跟随steps、反复查找lookup。必须给出具体原因reason。仅输出"
                      '{"memory":"...","overload":1,"steps":1,"lookup":1,"reason":"..."}', "memory")
        post = call(folder, condition+"_post", exam_prompt(profile, post_items, memory["data"]["memory"]), "exam")
        row = {"topic": topic_id, "profile": profile_id, "repetition": repetition, "condition": condition,
               "pre": score(pre["data"]["answers"], key), "baseline": score(baseline["data"]["answers"], key),
               "post": score(post["data"]["answers"], key),
               "burden": statistics.mean(memory["data"][k] for k in ("overload", "steps", "lookup")),
               "burden_reason": memory["data"].get("reason", ""),
               "learning_seconds": practice["elapsed_seconds"]+memory["elapsed_seconds"],
               "initial_chars": len(initial), "pre_answer_reference_exposure": condition == "A"}
        rows.append(row)
    dump(folder / "result.json", rows)
    return rows

def summarize(run_dir):
    rows = [r for p in run_dir.glob("*/result.json") for r in json.loads(p.read_text(encoding="utf-8"))]
    summary = {"conditions": {}}
    for condition in ("A", "B"):
        subset = [r for r in rows if r["condition"] == condition]
        if subset:
            summary["conditions"][condition] = {"n": len(subset), **{
                metric: statistics.mean(r[metric] for r in subset)
                for metric in ("pre", "baseline", "post", "burden", "learning_seconds", "initial_chars")},
                "gain": statistics.mean(r["post"]-r["pre"] for r in subset),
                "ceiling_rate": sum(r["post"] == 9 for r in subset)/len(subset)}
    pairs = {}
    for row in rows:
        pairs.setdefault((row["topic"], row["profile"], row["repetition"]), {})[row["condition"]] = row
    diffs = [v["B"]["post"]-v["A"]["post"] for v in pairs.values()]
    summary["paired_differences"] = diffs
    summary["mean_difference"] = statistics.mean(diffs) if diffs else None
    summary["wins_ties_losses"] = [sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)]
    summary["by_topic"] = {t: {c: statistics.mean(r["post"] for r in rows if r["topic"] == t and r["condition"] == c)
                                 for c in ("A", "B")} for t in sorted({r["topic"] for r in rows})}
    summary["by_profile"] = {p: {c: statistics.mean(r["post"] for r in rows if r["profile"] == p and r["condition"] == c)
                                   for c in ("A", "B")} for p in PROFILES if any(r["profile"] == p for r in rows)}
    dump(run_dir / "summary.json", summary)
    dump(run_dir / "scored_sessions.json", rows)
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", nargs="+", default=list(TOPICS), choices=list(TOPICS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT/"evaluation/private_runs/guided_ab_v2_20261202")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {"model": MODEL, "protocol_version": 2, "scenario_context": "explicit context prepended to every posttest proposition", "profiles": PROFILES, "topics": TOPICS,
                "repetitions": 3, "seed_role": "order only, not provider RNG",
                "scope": "frozen educational presentation simulation, not live UI/MCP or human trial"}
    manifest = args.output/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Protocol changed; use a new output directory")
    dump(manifest, protocol)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_pair, args.output, t, p, r): (t,p,r)
                   for t in args.topics for p in PROFILES for r in range(3)}
        for future in as_completed(futures):
            cell = futures[future]
            try:
                rows = future.result()
                print(json.dumps({"complete": cell, "scores": [(r["condition"],r["post"]) for r in rows]}), flush=True)
            except Exception as exc:
                failures.append({"cell": cell, "error_type": type(exc).__name__})
                print(json.dumps(failures[-1]), flush=True)
    dump(args.output/"failures.json", failures)
    print(json.dumps(summarize(args.output), ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
