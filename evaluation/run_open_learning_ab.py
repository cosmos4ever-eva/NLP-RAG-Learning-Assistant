"""Open-response formative pilot with blinded rubric grading; not human evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

from run_guided_learning_ab import PROFILES, ROOT, dump
from run_synthetic_student_pilot import post_model, extract_json, MODEL

DATA = {
 "word2vec": {
  "lesson": "CBOW用上下文向量的平均或和预测中心词；两个上下文集合若聚合向量相同，固定输出权重下预测分布相同。softmax将logit转为概率，二分类可用logit差计算。Word2Vec训练包含输入与输出两组参数，不能把输入输出向量必须相等当成定义。Skip-gram预测方向相反。",
  "practice": ["上下文向量(1,0)、(0,1)做平均是多少？", "两个窗口包含相同词但顺序不同，无序平均能区分词序吗？"],
  "feedback": "均值为(0.5,0.5)。无序平均对置换不变；相同聚合表示经过同一输出层会有相同预测分布。",
  "questions": [
   "CBOW上下文向量为(2,0)、(0,2)，取平均。输出候选词甲权重(1,1)，乙权重(-1,0)，无偏置。计算隐藏向量、两个logit以及甲的softmax概率，给出推导。",
   "构造两个词序不同但经典无序平均CBOW无法区分的上下文窗口，说明为什么固定输出层得到相同分布，并提出一个能区分词序的改造及其代价。",
   "审查实现：训练者把输入矩阵W和输出矩阵U在每次更新后强制设成相同，并声称这只是标准Word2Vec的等价加速，还用中心词预测上下文却把它叫CBOW。指出两处错误及强制共享参数的影响。"],
  "rubric": ["Q1给出h=(1,1)", "Q1给出logit甲2、乙-1", "Q1概率e^2/(e^2+e^-1)=1/(1+e^-3)，约0.9526",
              "Q2给出相同多重集合的不同词序窗口", "Q2解释置换不变且同h同输出层导致同分布", "Q2给出能打破置换不变的方案如有序拼接/位置相关权重，并说明参数或计算代价；仅加位置向量后无序求和不足",
              "Q3正确指出中心词预测上下文是Skip-gram", "Q3指出输入输出参数不要求相等", "Q3说明强制相等约束假设空间或优化，因此并非通常训练的等价加速"]
 },
 "morphology": {
  "lesson": "词干提取按规则裁剪，可能产生非词典词；词形还原利用词典和词性。表面形式相同可以有不同词义。检索精确率=相关且检出数/检出总数，召回率=相关且检出数/全部相关数。归一化可能提高召回，也可能合并异义词降低精度。处理必须在训练和推理时一致；词性错误会传播到还原。",
  "practice": ["检出4篇，其中2篇相关；全库5篇相关，精确率和召回率是多少？", "把名词saw（锯）和动词saw（see的过去式）都映射成see有何风险？"],
  "feedback": "精确率2/4=0.5，召回率2/5=0.4。把名词saw错误映射为see会造成异义合并，增加误检。",
  "questions": [
   "固定查询意图为see动词。四文档：d1仅含动词saw且相关；d2仅含名词saw且不相关；d3仅含动词see且相关；d4仅含名词saw且不相关。查询字符串为saw。表面精确匹配检索所有含saw的文档；理想词性还原把动词saw变see、名词saw保留，查询按动词还原。分别列出检出集合并算精确率、召回率。若把d2词性误判为动词，重算后一策略两指标。",
   "反驳‘归一化程度越强，检索效果一定越好’：构造一个至少含两文档、明确相关性与映射规则的最小反例，计算归一化前后精确率，并说明为什么不能只看召回。",
   "某分类器训练时用stemming，线上改为lemmatization且沿用原词表。线上未登录词增多，开发者认为证明lemmatization本身更差。诊断混杂因素，设计公平对照，并说明如何检查词性错误传播。"],
  "rubric": ["Q1表面检出{d1,d2,d4}，P=1/3,R=1/2", "Q1理想还原检出{d1,d3}，P=1,R=1", "Q1误判d2后检出{d1,d2,d3}，P=2/3,R=1",
              "Q2明确文档、查询、相关性和归一化映射", "Q2正确计算精度下降的数值反例", "Q2解释过度合并造成误检及召回不能单独表示效果",
              "Q3指出训练推理预处理不一致与词表失配", "Q3公平对照为两种方案各自训练并保持各自训练推理一致且同数据划分", "Q3提出检查POS错误到lemma和最终预测的传播并分层对照"]
 },
 "sequence": {
  "lesson": "HMM路径联合概率是初始状态概率、每步发射概率、相邻状态转移概率的乘积。前向算法求所有路径概率之和；Viterbi求最大路径，并记录回溯指针。逐位置选择最大发射概率忽略转移，可能失败。log域将乘法改成加法；前向的求和需log-sum-exp，Viterbi使用max。动态规划能够压缩历史依赖于未来只依赖所保留状态这一性质。",
  "practice": ["两条路径概率0.2、0.1，前向与Viterbi目标值分别是多少？", "为何只比较每个位置的发射概率不足以保证整条路径最佳？"],
  "feedback": "前向求和0.3；Viterbi取最大0.2。转移和初始概率影响整条路径，局部发射最大可能错过全局最优；需记录前驱以恢复路径。",
  "questions": [
   "两状态A/B，初始概率均0.5。观测x的发射概率A=0.9,B=0.8；观测y的发射概率A=0.9,B=0.1。转移AA=0.1,AB=0.9,BA=0.9,BB=0.1。给定观测xy，列出四条路径的联合概率，求前向总概率、Viterbi路径及概率；比较逐位置发射最大法。",
   "调试代码：开发者在log域把前向递推写为 max_i(log_alpha_i+log_a_ij)+log_b_j，并说max是求和的数值稳定版本。解释它实际改变了什么目标，写正确的前向log递推；若要输出Viterbi路径还缺少什么信息？",
   "序列打分额外含‘第一次出现A与最后一次出现B之间距离的奖励’，该奖励不能写成相邻状态局部分数。开发者仍只保留每时刻每当前标签的最高分前缀。解释为什么可能丢掉最优全局路径，并给出可行修复及复杂度影响。"],
  "rubric": ["Q1四路径AA=.0405,AB=.0405,BA=.324,BB=.004", "Q1前向总概率.409，Viterbi BA概率.324", "Q1逐位置发射最大为AA概率.0405，非最优",
              "Q2指出max替换求和改变目标为最优路径而非观测总概率", "Q2给出logsumexp_i(logalpha_i+loga_ij)+logb_j", "Q2指出恢复路径需要前驱指针与末端回溯",
              "Q3说明同当前标签的前缀可能有不同历史导致不同未来奖励", "Q3提出扩充状态记录首次A/最近B位置等充分历史或穷举完整路径后评分", "Q3说明扩充状态使状态数/计算增大，穷举通常指数级，不能保证原O(TK²)复杂度"]
 }
}

def validate(data, kind):
    if kind == "exam":
        if set(data) != {"Q1", "Q2", "Q3"} or not all(isinstance(x,str) and x.strip() for x in data.values()):
            raise ValueError("Expected Q1/Q2/Q3 text")
    if kind == "study":
        if not isinstance(data["memory"], str) or type(data["burden"]) is not int or not 1 <= data["burden"] <= 5:
            raise ValueError("Invalid memory/burden")
        data["memory"] = data["memory"][:800]
    if kind == "practice" and (set(data) != {"P1","P2"} or not all(isinstance(x,str) for x in data.values())):
        raise ValueError("Expected P1/P2")
    return data

def call(folder, name, prompt, kind, system="你是模拟学习者。按照画像如实回答，不要故意答错。仅输出JSON。"):
    file = folder/(name+".json")
    digest = hashlib.sha256((system+prompt).encode()).hexdigest()
    if file.exists():
        row=json.loads(file.read_text(encoding="utf-8"))
        if row["sha256"] != digest: raise ValueError("Prompt changed")
        return row["data"]
    start=time.monotonic()
    raw, usage=post_model(os.environ["DEEPSEEK_API_KEY"], [{"role":"system","content":system},{"role":"user","content":prompt}], max_tokens=2600)
    dump(folder/(name+"_raw.json"), {"prompt":prompt,"system":system,"raw":raw,"usage":usage,"seconds":time.monotonic()-start})
    data=validate(extract_json(raw),kind)
    dump(file,{"sha256":digest,"data":data})
    return data

def grade(folder, name, answers, topic):
    # No condition/profile/learning transcript reaches the judge.
    prompt=("按九条冻结标准逐项判分，只有答案明确支持才给1，否则0。每个给1的条目必须引用学生答案的连续原文quote；"
            "不得用标准答案替学生补充。仅输出{\"items\":[{\"id\":1,\"pass\":true,\"quote\":\"原文\",\"reason\":\"...\"},...]}，"
            "恰好9项，id=1到9。\n题目："+json.dumps(topic["questions"],ensure_ascii=False)+
            "\n评分标准："+json.dumps(topic["rubric"],ensure_ascii=False)+"\n学生答案："+json.dumps(answers,ensure_ascii=False))
    data=call(folder,name,prompt,"grade","你是严格的条件盲化评分员。只依据提供的题目、标准和学生答案评分。仅输出JSON。")
    items=data["items"]
    if len(items)!=9 or {x["id"] for x in items}!=set(range(1,10)): raise ValueError("Invalid judge IDs")
    for item in items:
        if type(item["pass"]) is not bool: raise ValueError("Invalid judge boolean")
        if item["pass"] and (not item["quote"] or item["quote"] not in answers[f"Q{(item['id']-1)//3+1}"]):
            raise ValueError("Judge evidence not verbatim in target answer")
    return sum(x["pass"] for x in items)

def run_pair(run_dir,t,p):
    folder=run_dir/f"{t}_{p}";folder.mkdir(exist_ok=True)
    topic=DATA[t];profile=PROFILES[p]
    exam="\n开放式独立后测：逐题给出推导和解释，不知道就明确说明。仅输出{\"Q1\":\"...\",\"Q2\":\"...\",\"Q3\":\"...\"}。题目："+json.dumps(topic["questions"],ensure_ascii=False)
    baseline=call(folder,"baseline",f"画像：{profile}。未接受本次教学。"+exam,"exam")
    conditions=["A","B"];random.Random(t+p).shuffle(conditions)
    answers={"baseline":baseline};memories={}
    for c in conditions:
        first=topic["lesson"]+"\n练习："+json.dumps(topic["practice"],ensure_ascii=False)
        if c=="A":first+="\n参考反馈："+topic["feedback"]
        practice=call(folder,c+"_practice",f"画像：{profile}\n材料：{first}\n仅输出两题回答JSON：{{\"P1\":\"...\",\"P2\":\"...\"}}","practice")
        memory=call(folder,c+"_memory",f"画像：{profile}\n之前材料：{first}\n你的回答：{json.dumps(practice,ensure_ascii=False)}\n"
                    f"本步反馈：{topic['feedback'] if c=='B' else '反馈已包含在之前材料中，请回顾。'}\n"
                    "仅输出{\"memory\":\"不超过800字的学习记录\",\"burden\":1,\"reason\":\"具体信息负担原因\"}。"
                    "burden为1到5整数，1最轻5最重；这是模拟主观评价。","study")
        memories[c]=memory
        answers[c]=call(folder,c+"_post",f"画像：{profile}\n只携带以下学习记录进入新会话：{memory['memory']}"+exam,"exam")
    # Random opaque judge IDs; mapping saved outside judge inputs.
    order=list(answers);random.Random("blind"+t+p).shuffle(order)
    mapping={c:f"S{i+1}" for i,c in enumerate(order)};dump(folder/"blind_map.json",mapping)
    scores={c:grade(folder,"judge_"+mapping[c],answers[c],topic) for c in order}
    row={"topic":t,"profile":p,"baseline":scores["baseline"],"A":scores["A"],"B":scores["B"],
         "burden_A":memories["A"]["burden"],"burden_B":memories["B"]["burden"],
         "reason_A":memories["A"].get("reason",""),"reason_B":memories["B"].get("reason","")}
    dump(folder/"result.json",row)
    return row

def report(run_dir,failures,planned_pairs=12):
    rows=[json.loads(f.read_text(encoding="utf-8")) for f in sorted(run_dir.glob("*/result.json"))]
    summary={"valid_pairs":len(rows),"planned_pairs":planned_pairs,"failures":failures}
    for metric in ("baseline","A","B","burden_A","burden_B"):
        summary[metric]=statistics.mean(r[metric] for r in rows) if rows else None
    summary["paired_diffs"]=[r["B"]-r["A"] for r in rows]
    summary["by_topic"]={t:{m:statistics.mean(r[m] for r in rows if r["topic"]==t) for m in ("baseline","A","B")}
                         for t in DATA if any(r["topic"]==t for r in rows)}
    dump(run_dir/"summary.json",summary);dump(run_dir/"scored_pairs.json",rows)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=ROOT/"evaluation/private_runs/open_ab_v1_20261202")
    parser.add_argument("--corrected-sequence", action="store_true", help="Run only corrected sequence topic in a fresh output directory")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    topics=list(DATA)
    if args.corrected_sequence:
        correct_sequence()
        topics=["sequence"]
    manifest={"model":MODEL,"profiles":PROFILES,"data":DATA,"version":2 if args.corrected_sequence else 1,"scope":"fixed-material simulated pilot; same-model blinded judge"}
    path=args.output/"manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=manifest:raise ValueError("Protocol mismatch")
    dump(path,manifest);failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run_pair,args.output,t,p):(t,p) for t in topics for p in PROFILES}
        for f in as_completed(futures):
            try:print(json.dumps(f.result(),ensure_ascii=False),flush=True)
            except Exception as exc:
                failure={"pair":futures[f],"error":type(exc).__name__,"detail":str(exc) if isinstance(exc,ValueError) else "request failed"}
                failures.append(failure);print(json.dumps(failure),flush=True)
    dump(args.output/"failures.json",failures);report(args.output,failures,len(topics)*len(PROFILES))
    if failures:raise SystemExit(1)

def correct_sequence():
    topic=DATA["sequence"]
    topic["questions"][0]="两状态A/B，初始概率均0.5。观测符号为x/y/z，发射分布A为(0.6,0.4,0)，B为(0.5,0.1,0.4)。转移AA=0.1,AB=0.9,BA=0.9,BB=0.1。给定观测xy，列出四条路径的联合概率，求前向总概率、Viterbi路径及概率；比较逐位置发射最大法。"
    topic["rubric"][:3]=["Q1四路径AA=.012,AB=.027,BA=.09,BB=.0025", "Q1前向总概率.1315，Viterbi BA概率.09", "Q1逐位置发射最大为AA概率.012，非最优"]


if __name__=="__main__":main()
