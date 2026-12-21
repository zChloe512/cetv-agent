# -*- coding: utf-8 -*-
"""
CETV 文稿审校引擎
================
不依赖大模型的确定性审校。把"第一铁律：新闻客观性与真实"变成可执行的机器检查。

核心能力（按价值排序）：
1. 同期声保真度检测 —— 成稿同期声 vs 采访原话的字级比对，判定是否被润色
2. 数字溯源校验 —— 成稿里每个数字是否能在素材中找到出处
3. 实体溯源校验 —— 人名/职务/单位是否来自素材
4. 禁用词拦截 —— 大词/模糊描述/冗余连接词
5. 结构与字数校验 —— 导语80-100字、报题80-150字、句长上限
6. 平台格式校验 —— 新闻网电头/对称标题/称呼规范

设计原则：机器能判定的绝不交给模型；模型判定的（画面感、逻辑）给提示不给结论。
"""

import re
import json
import os
import difflib
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple

CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus")


def _load(name: str) -> dict:
    path = os.path.join(CORPUS_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


RULES = _load("rules.json")
SCRIPTS = _load("scripts.json")
TRANSCRIPTS = _load("transcripts.json")

# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

PUNCT = r"[\s，。！？、；：“”‘’（）《》—…·,.!?;:\"'()\[\]\-—~]"


def strip_all(text: str) -> str:
    """去掉全部标点与空白，只留实字，用于保真度比对。"""
    return re.sub(PUNCT, "", text or "")


def cn_len(text: str) -> int:
    """中文字数：去标点后的实字数。"""
    return len(strip_all(text))


def split_sentences(text: str) -> List[str]:
    """按句末标点切句。"""
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?])", text)
    return [p.strip() for p in parts if p.strip()]


def split_clauses(text: str) -> List[str]:
    """按逗号/分号切分句，用于长句检测。"""
    if not text:
        return []
    parts = re.split(r"[，,；;]", text)
    return [p.strip() for p in parts if p.strip()]


NUM_PATTERN = re.compile(
    # 注意：不能用 (?<![\w.])。Python 的 \w 会匹配中文，"了150名"里的"了"
    # 会让负向断言失败，导致所有紧邻中文的数字都被漏掉。只排除数字/字母/小数点。
    r"(?<![0-9A-Za-z_.])"
    r"(\d+(?:\.\d+)?)"
    r"\s*"
    r"(%|％|个|名|人|所|家|支|条|米|公里|元|万|万元|亿|年|月|日|天|周|次|届|级|倍|秒|分钟|小时|度|分|张|份|篇|项|类|款|种|处|座|栋|层|楼|室|间|台|辆|套|件|斤|克|吨|升|毫升)?"
)

CN_NUM_PATTERN = re.compile(
    r"([零一二三四五六七八九十百千万两]+)\s*"
    r"(个|名|人|所|家|支|条|米|公里|元|万|年|月|日|天|周|次|届|级|倍|张|份|篇|项|类|款|种|处|座|栋|层|楼|室|间|台|辆|套|件)"
)

CN_NUM_MAP = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}


def cn_to_int(s: str) -> Optional[int]:
    """把'一百五十''二十''三'这类中文数字转成整数，用于与阿拉伯数字交叉核对。"""
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total, section = 0, 0
    unit = {"十": 10, "百": 100, "千": 1000}
    big = {"万": 10000, "亿": 100000000}
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in CN_NUM_MAP:
            section = section * 10 + CN_NUM_MAP[ch] if section and s[i - 1] in unit else CN_NUM_MAP[ch]
        elif ch in unit:
            section = (section or 1) * unit[ch]
        elif ch in big:
            total += (section or 1) * big[ch]
            section = 0
        else:
            return None
        i += 1
    return total + section


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------

@dataclass
class Issue:
    level: str          # block 阻断 / warn 警告 / info 提示
    code: str           # 规则编号
    category: str       # 类别
    message: str        # 人话说明
    evidence: str = ""  # 原文片段
    fix: str = ""       # 修改建议
    location: str = ""  # 定位：导语/正文2/同期声1...

    def to_dict(self):
        return asdict(self)


@dataclass
class AuditReport:
    platform: str
    score: int = 100
    grade: str = "A"
    issues: List[Issue] = field(default_factory=list)
    metrics: Dict = field(default_factory=dict)
    passed: bool = True

    def add(self, level, code, category, message, evidence="", fix="", location=""):
        self.issues.append(Issue(level, code, category, message, evidence, fix, location))

    def finalize(self):
        penalty = {"block": 15, "warn": 5, "info": 1}
        self.score = max(0, 100 - sum(penalty.get(i.level, 1) for i in self.issues))
        self.passed = not any(i.level == "block" for i in self.issues)
        if self.score >= 90:
            self.grade = "A"
        elif self.score >= 75:
            self.grade = "B"
        elif self.score >= 60:
            self.grade = "C"
        else:
            self.grade = "D"
        return self

    def to_dict(self):
        return {
            "platform": self.platform,
            "score": self.score,
            "grade": self.grade,
            "passed": self.passed,
            "issues": [i.to_dict() for i in self.issues],
            "metrics": self.metrics,
            "counts": {
                "block": sum(1 for i in self.issues if i.level == "block"),
                "warn": sum(1 for i in self.issues if i.level == "warn"),
                "info": sum(1 for i in self.issues if i.level == "info"),
            },
        }


# --------------------------------------------------------------------------
# 检查器 1：禁用词
# --------------------------------------------------------------------------

def check_banned_words(text: str, report: AuditReport, location: str = ""):
    banned = RULES["banned_words"]
    for category, words in banned.items():
        if category.startswith("_"):
            continue
        for w in words:
            if w in text:
                idx = text.find(w)
                ev = text[max(0, idx - 14): idx + len(w) + 14]
                level = "block" if category in ("big_words", "vague") else "warn"
                report.add(
                    level, f"BAN-{category[:4].upper()}", "禁用词",
                    f"出现{'大词套话' if category == 'big_words' else '模糊描述' if category == 'vague' else '冗余连接词'}「{w}」",
                    evidence=ev,
                    fix=_suggest_replace(w),
                    location=location,
                )


def _suggest_replace(word: str) -> str:
    """给常见禁用词一个具体的替换方向，而不是只说'删掉'。"""
    table = {
        "气氛热烈": "换成具体画面：'展位前排起长队' / '鼓声一阵接着一阵'",
        "备受青睐": "换成动作：'不少学生排队体验'",
        "取得了良好效果": "换成数据或个案：'锅不够用' / '100名用户完成测试'",
        "受到了广泛好评": "换成一条具体反馈原话",
        "同学们纷纷表示": "直接引一句原话，删掉这句引导",
        "同频共振": "删掉，用具体动作连接两件事",
        "闭环": "换成具体机制描述：'保研基地+反哺球队'",
        "赋能": "换成'提供''支持''教会'",
        "深度赋能": "删掉",
        "沉浸式体验": "换成'亲手包粽子''自己划龙舟'",
        "如火如荼": "删掉，直接给画面",
        "热闹非凡": "换成'每个摊位前都围了不少人'",
        "推向高潮": "删掉，动作本身已经够",
        "精彩纷呈": "换成具体节目清单",
        "亮点纷呈": "换成具体亮点",
        "生动实践": "删掉，或换成'一次尝试'",
        "保驾护航": "换成'提供经费与器材''调配课程'",
        "高度重视": "换成具体做了什么",
        "深度融合": "换成'把龙舟和民俗展演放在一起办'",
        "据悉": "能省则省，直接说",
        "值得一提的是": "一个稿子里最多用一次，能删就删",
        "高质量发展": "政策词，慎用",
        "更加充分地就业": "政策表述，保留但别滥用",
    }
    return table.get(word, "删掉或换成具体动作/数据")


# --------------------------------------------------------------------------
# 检查器 2：同期声保真度（核心）
# --------------------------------------------------------------------------

def _ngrams(s: str, n: int = 3) -> set:
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else ({s} if s else set())


def quote_fidelity(draft_quote: str, raw_material: str) -> Dict:
    """
    计算成稿同期声相对原始素材的保真度。

    指标：
      - recall      : 成稿中的字有多少能在原话里找到（低=被改写/编造）
      - keyterm_hit : 成稿的关键词有多少在素材里出现过（区分"被润色"和"素材缺口"）
      - longest     : 最长公共子串长度

    判定逻辑：
      recall >= 0.90                    → 只做了删减，合格
      0.62 <= recall < 0.90 且关键词命中高 → 语序重构，需人工确认
      recall < 0.62 且关键词命中高       → 疑似润色，阻断
      关键词命中 < 0.35                 → 素材缺口（这段话不来自本次采访），阻断并追问
    """
    a = strip_all(draft_quote)
    b = strip_all(raw_material)
    if not a or not b:
        return {"recall": 0.0, "keyterm_hit": 0.0, "longest": 0,
                "verdict": "no_data", "changed_spans": [], "missing_keyterms": []}

    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    recall = matched / len(a)

    # 关键词命中：成稿里的 4 字实词片段是否在素材中出现
    sample = sorted(_ngrams(a, 4), key=len, reverse=True)[:60]
    hit = sum(1 for g in sample if g in b)
    keyterm_hit = hit / len(sample) if sample else 0.0

    # 找出成稿中没被原话覆盖的片段（截断，避免输出过长）
    changed = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        seg = a[i1:i2]
        if len(seg) >= 2:
            changed.append({"op": tag, "draft": seg[:24],
                            "raw": b[j1:j2][:24] if j2 > j1 else "", "pos": i1})

    longest = max((block.size for block in sm.get_matching_blocks()), default=0)
    th = RULES["quote_fidelity"]["similarity_threshold"]
    missing = [g for g in sample if g not in b][:6]

    if keyterm_hit < 0.35:
        verdict = "not_in_source"
    elif recall >= 0.90:
        verdict = "clean"
    elif recall >= th:
        verdict = "restructured"
    else:
        verdict = "polished"

    return {
        "recall": round(recall, 3),
        "keyterm_hit": round(keyterm_hit, 3),
        "longest": longest,
        "verdict": verdict,
        "changed_spans": changed[:6],
        "missing_keyterms": missing,
    }


def check_quote_fidelity(quotes: List[Dict], raw_material: str, report: AuditReport):
    """quotes: [{'speaker':..,'title':..,'text':..,'location':..}]"""
    results = []
    if not raw_material or not raw_material.strip():
        report.add("warn", "QF-NORAW", "同期声",
                   "未提供采访原始素材，无法校验同期声保真度",
                   fix="粘贴采访录音转写文字，引擎才能逐字比对")
        report.metrics["quote_fidelity"] = results
        return results

    for i, q in enumerate(quotes, 1):
        text = q.get("text", "")
        loc = q.get("location") or f"同期声{i}"
        r = quote_fidelity(text, raw_material)
        r["speaker"] = q.get("speaker", "")
        r["location"] = loc
        results.append(r)

        if r["verdict"] == "not_in_source":
            kw = "、".join(f"「{k}」" for k in r["missing_keyterms"][:3])
            report.add(
                "block", "QF-NOSRC", "同期声",
                f"{loc} 的内容在本次采访素材中找不到出处（关键词命中仅 {r['keyterm_hit']:.0%}）",
                evidence=kw or text[:40],
                fix="这条话可能来自另一场采访或现场观察。请确认来源：① 补传那场采访的转写；"
                    "② 确认是记者现场记录（应改写为旁白，不作引语）；③ 删除这条同期声。"
                    "无素材支撑时不得保留直接引语。",
                location=loc,
            )
        elif r["verdict"] == "polished":
            spans = "、".join(f"「{c['draft']}」" for c in r["changed_spans"][:4])
            report.add(
                "block", "QF-POLISH", "同期声",
                f"{loc} 与采访原话偏离过大（字级召回 {r['recall']:.0%}），疑似被润色或编造",
                evidence=spans or text[:40],
                fix="同期声只能删减（去口癖、语气词、结巴），不能改词、换序、润色。回到原话重写。",
                location=loc,
            )
        elif r["verdict"] == "restructured":
            spans = "、".join(f"「{c['draft']}」" for c in r["changed_spans"][:3])
            report.add(
                "warn", "QF-RESTRUCT", "同期声",
                f"{loc} 存在语序重构（字级召回 {r['recall']:.0%}），超出'只删不改'边界",
                evidence=spans,
                fix="确认是编辑的主动重排而非润色。若只是想要更顺，改成旁白，不要动引语。",
                location=loc,
            )
        # 引用块内的禁用词不拦（引语保真优先），但标记
        for w in RULES["banned_words"]["big_words"]:
            if w in text:
                report.add("info", "QF-BANWORD", "同期声",
                           f"{loc} 引语中出现大词「{w}」——属受访者原话则保留，不属则须改",
                           evidence=w, location=loc)
    report.metrics["quote_fidelity"] = results
    return results


# --------------------------------------------------------------------------
# 检查器 3：数字溯源（核心）
# --------------------------------------------------------------------------

def extract_numbers(text: str) -> List[Tuple[str, str, int]]:
    """返回 [(数字串, 单位, 位置)]"""
    out = []
    for m in NUM_PATTERN.finditer(text or ""):
        out.append((m.group(1), m.group(2) or "", m.start()))
    for m in CN_NUM_PATTERN.finditer(text or ""):
        out.append((m.group(1), m.group(2) or "", m.start()))
    return out


def _number_in_material(num: str, unit: str, material: str) -> bool:
    """数字是否在素材中出现过。阿拉伯数字、中文数字、约数都算命中。"""
    if not material:
        return False
    mat = strip_all(material)
    raw = material
    # 直接出现
    if num in raw or num in mat:
        return True
    # 中文数字 ↔ 阿拉伯数字互转
    v = cn_to_int(num)
    if v is not None:
        if str(v) in raw or str(v) in mat:
            return True
        if f"{v:,}" in raw:
            return True
    if num.isdigit():
        try:
            n = int(num)
        except ValueError:
            n = None
        if n is not None:
            # 150 → 一百五十 / 150名 / 150余
            for form in (str(n), f"{n:,}"):
                if form in raw:
                    return True
    return False


WHITELIST_NUM_CONTEXT = ("届", "级", "年", "月", "日", "楼", "层", "室", "栋", "座",
                         "教", "班", "点", "分", "秒")


def check_number_traceability(text: str, raw_material: str, report: AuditReport,
                              location: str = "", context_note: str = ""):
    """成稿中的每个数字都必须能在素材中找到出处。"""
    material = raw_material or ""
    unverified = []
    for num, unit, pos in extract_numbers(text):
        # 楼层、门牌、届数这类结构性数字不追溯
        if unit in WHITELIST_NUM_CONTEXT or (unit == "" and len(num) <= 2):
            continue
        if not _number_in_material(num, unit, material):
            ev = text[max(0, pos - 12): pos + len(num) + len(unit) + 12]
            unverified.append({"num": num + unit, "context": ev})
            report.add(
                "block", "NUM-UNVERIFIED", "事实核查",
                f"数字「{num}{unit}」在采访素材中找不到出处",
                evidence=ev,
                fix="补采访确认，或删除该数字。切勿凭印象填数。",
                location=location,
            )
    report.metrics.setdefault("numbers_checked", 0)
    report.metrics["numbers_checked"] += len(extract_numbers(text))
    report.metrics.setdefault("numbers_unverified", [])
    report.metrics["numbers_unverified"].extend(unverified)


# --------------------------------------------------------------------------
# 检查器 4：实体溯源
# --------------------------------------------------------------------------

def check_entity_traceability(text: str, raw_material: str, report: AuditReport,
                              location: str = ""):
    """人名/职务是否来自素材。抓'记者'式的凭空署名。"""
    material = strip_all(raw_material or "")
    if not material:
        return
    # 常见职务后缀 + 姓名的模式
    pats = [
        (r"([\u4e00-\u9fa5]{2,4}(?:·[\u4e00-\u9fa5]{2,6})?)\s*(?:表示|指出|强调|认为|介绍|坦言|说)", "人物+公文动词"),
        (r"([\u4e00-\u9fa5]{2,12}(?:学院|大学|中心|部|处|协会|委员会|公司|集团))\s*([\u4e00-\u9fa5]{2,4}(?:·[\u4e00-\u9fa5]{2,6})?)\s*(?:副院长|部长|主任|书记|院长|老师|教授|学生|负责人|教练|经理|师傅)", "单位+职务+姓名"),
    ]
    for pat, kind in pats:
        for m in re.finditer(pat, text):
            name = m.group(1)
            if cn_len(name) < 2:
                continue
            if strip_all(name) not in material:
                report.add(
                    "warn", "ENT-UNVERIFIED", "事实核查",
                    f"{kind}中的「{name}」在素材中未出现",
                    evidence=text[max(0, m.start() - 10): m.end() + 10],
                    fix="核对姓名写法（注意同音字），或回采访确认",
                    location=location,
                )


# --------------------------------------------------------------------------
# 检查器 5：结构与字数
# --------------------------------------------------------------------------

def _blk_text(p) -> str:
    """正文段可能是纯字符串，也可能是 {'label':..,'text':..}。两种都要吃下。"""
    if isinstance(p, dict):
        return p.get("text", "") or ""
    return p or ""


def check_structure(blocks: Dict, report: AuditReport, platform: str = "tv_script"):
    """
    blocks: {'lead': str, 'body': [str | {'label','text'}], 'quotes': [{'speaker','title','text'}], 'ending': str}
    """
    spec = RULES["structure"]["tv_script"]
    lead = blocks.get("lead", "") or ""
    if isinstance(lead, dict):
        lead = lead.get("text", "") or ""
    body = [_blk_text(p) for p in blocks.get("body", []) or []]
    quotes = blocks.get("quotes", []) or []
    ending = blocks.get("ending", "") or ""
    if isinstance(ending, dict):
        ending = ending.get("text", "") or ""

    # 导语
    lo, hi = 80, 100
    n = cn_len(lead)
    report.metrics["lead_chars"] = n
    if n == 0:
        report.add("block", "ST-NOLEAD", "结构", "缺少导语", fix="导语80-100字：时间+地点+事件+核心数据")
    elif n < lo - 15:
        report.add("warn", "ST-LEADSHORT", "结构",
                   f"导语 {n} 字，偏短（标准 {lo}-{hi}）",
                   evidence=lead[:50], fix="补核心数据或最高荣誉，直接亮底牌", location="导语")
    elif n > hi + 25:
        report.add("warn", "ST-LEADLONG", "结构",
                   f"导语 {n} 字，偏长（标准 {lo}-{hi}）",
                   evidence=lead[:50], fix="导语极简，把背景挪到正文1", location="导语")
    else:
        report.add("info", "ST-LEADOK", "结构", f"导语 {n} 字，符合标准", location="导语")

    # 导语要素
    if lead:
        missing = []
        if not re.search(r"近日|日前|前不久|近期|\d+月\d+日|\d+年", lead):
            missing.append("时间")
        if not re.search(r"[\u4e00-\u9fa5]{2,10}(?:大学|学院|操场|体育馆|礼堂|餐厅|食堂|楼|中心|校区|湖)", lead):
            missing.append("地点")
        # 数据：阿拉伯数字或中文数字都算（"第六十四届"也是数据）
        if not re.search(r"\d|[零一二三四五六七八九十百千万两]{2,}", lead):
            missing.append("核心数据")
        if missing:
            report.add("warn", "ST-LEADELEM", "结构",
                       f"导语缺少要素：{'、'.join(missing)}",
                       evidence=lead[:60],
                       fix="导语必须交代时间、地点、事件、核心数据/最高荣誉",
                       location="导语")

    # 正文段数
    if len(body) < 3:
        report.add("block", "ST-BODYFEW", "结构",
                   f"正文只有 {len(body)} 段，低于倒金字塔最低要求（3段）",
                   fix="至少：痛点/破局/群像三段")
    elif len(body) > 5:
        report.add("warn", "ST-BODYMORE", "结构",
                   f"正文 {len(body)} 段，超过5段，镜头会散",
                   fix="合并功能重复的段落")

    # 同期声数量
    if len(quotes) < 2:
        report.add("block", "ST-QUOTEONE", "结构",
                   f"只有 {len(quotes)} 条同期声",
                   fix="至少2条：一条印证痛点/执行者视角，一条受益者真实感受")

    # 段落长度
    for i, p in enumerate(body, 1):
        n = cn_len(p)
        if n > 180:
            report.add("warn", "ST-PARALONG", "结构",
                       f"正文{i} {n} 字，超出单段上限 180 字",
                       evidence=p[:40], fix="拆段，或把部分内容转为同期声", location=f"正文{i}")
        if n < 30:
            report.add("info", "ST-PARASHORT", "结构",
                       f"正文{i} 仅 {n} 字，信息量偏低", location=f"正文{i}")

    # 同期声信息完整性
    for i, q in enumerate(quotes, 1):
        if not q.get("speaker"):
            report.add("warn", "ST-QNAME", "结构",
                       f"同期声{i} 缺受访者姓名", fix="素材缺姓名时用职务代替，并在STEP1标为缺口",
                       location=f"同期声{i}")
        if not q.get("title"):
            report.add("block", "ST-QTITLE", "结构",
                       f"同期声{i} 缺职务/身份标注",
                       fix="格式：单位+职务/年级+姓名",
                       location=f"同期声{i}")
        elif not re.search(r"大学|学院|中心|部|处|公司|协会|系|馆|餐厅|食堂", q.get("title", "")):
            report.add("warn", "ST-QTITLE2", "结构",
                       f"同期声{i} 职务标注不完整：{q.get('title')}",
                       fix="补全单位全称，如'武汉科技大学体育学院副院长'",
                       location=f"同期声{i}")

    report.metrics["body_count"] = len(body)
    report.metrics["quote_count"] = len(quotes)
    report.metrics["total_chars"] = cn_len(lead) + sum(cn_len(p) for p in body) + \
        sum(cn_len(q.get("text", "")) for q in quotes) + cn_len(ending)


# --------------------------------------------------------------------------
# 检查器 6：句式
# --------------------------------------------------------------------------

def check_sentence_style(text: str, report: AuditReport, location: str = ""):
    sl = RULES["sentence_level"]
    cw = sl.get("max_clause_chars", 33)
    cb = sl.get("block_clause_chars", 45)
    sw = sl.get("max_sentence_chars", 90)

    # 分句（逗号处换气，是播音员真正的呼吸单位）
    for c in split_clauses(text):
        n = cn_len(c)
        if n > cb:
            report.add("block", "SY-LONGCLAUSE2", "句式",
                       f"分句 {n} 字，超出语料 P95（{cw} 字）太多，播音员换不过气",
                       evidence=c[:45], fix="在这个分句里再断一次，或拆成两句", location=location)
        elif n > cw:
            report.add("warn", "SY-LONGCLAUSE", "句式",
                       f"分句 {n} 字，超出语料 P95（{cw} 字），换气偏紧",
                       evidence=c[:45], fix="在动作处断开，把长分句拆短", location=location)

    # 整句（防止一句里塞太多逗号）
    for s in split_sentences(text):
        n = cn_len(s)
        if n > sw:
            report.add("block", "SY-LONGSENT2", "句式",
                       f"整句 {n} 字，超出语料上限（{sw} 字），必须断句",
                       evidence=s[:45], fix="拆成两句，不要靠逗号硬连", location=location)
        # 一句里的逗号数
        commas = len(re.findall(r"[，,；;]", s))
        if commas >= 6:
            report.add("warn", "SY-COMMA", "句式",
                       f"一句话里有 {commas} 个逗号，节奏拖沓",
                       evidence=s[:45], fix="拆成两句", location=location)

    for w in sl["forbidden_attribution"]:
        if re.search(rf"[\u4e00-\u9fa5]{{2,4}}{w}[：:]", text):
            report.add("warn", "SY-ATTRIB", "句式",
                       f"出现公文式引述「……{w}：」",
                       evidence=text[:40],
                       fix="不用'某某表示'，用逻辑词过渡（'为了打破偏见……''正如赛场上……'）",
                       location=location)
    for w in sl["forbidden_openers"]:
        if text.strip().startswith(w):
            report.add("warn", "SY-OPENER", "句式",
                       f"以「{w}」开头", evidence=text[:30],
                       fix="换成时间/地点/动作开头，或把'为了'挪到句中", location=location)
    for w in sl["weak_verbs"]:
        cnt = text.count(w)
        if cnt >= 2:
            report.add("info", "SY-WEAKVERB", "句式",
                       f"弱动词「{w}」出现 {cnt} 次",
                       fix="换成动作：出拳/格挡/穿上/煮/端/碰拳", location=location)


def check_action_density(text: str, report: AuditReport, location: str = ""):
    """画面感：统计动词密度。动词太少=形容词堆砌。"""
    strong = RULES["sentence_level"]["strong_verbs_whitelist"]
    weak = RULES["sentence_level"]["weak_verbs"]
    n = cn_len(text)
    if n < 20:
        return
    hits = sum(1 for v in strong if v in text)
    weak_hits = sum(text.count(w) for w in weak)
    report.metrics.setdefault("verb_density", {})
    report.metrics["verb_density"][location or "全文"] = {
        "strong": hits, "weak": weak_hits, "chars": n,
        "per_100": round(hits / n * 100, 1),
    }
    if hits == 0 and n > 40:
        report.add("warn", "SY-NOVERB", "画面感",
                   "整段没有可拍摄的动作，全是叙述",
                   evidence=text[:45],
                   fix="动词打底、画面先行。例：'战鼓声接踵而至''出拳有力、格挡利落'",
                   location=location)


# --------------------------------------------------------------------------
# 检查器 7：标题与报题
# --------------------------------------------------------------------------

def check_title(title: str, report: AuditReport):
    spec = RULES["title"]
    n = cn_len(title)
    report.metrics["title_chars"] = n
    if n == 0:
        report.add("block", "TT-NONE", "标题", "缺少标题", fix="动词 + 核心反差/新闻点 + 情绪/意义")
        return
    if n > spec["max_chars"] + 4:
        report.add("warn", "TT-LONG", "标题", f"标题 {n} 字，偏长（建议 ≤{spec['max_chars']}）",
                   evidence=title, fix="砍掉修饰语，保留动词+反差")
    if title[-1] in "。，；：、":
        report.add("block", "TT-ENDPUNCT", "标题",
                   f"标题以「{title[-1]}」结尾", evidence=title,
                   fix="标题结尾不加句号、逗号")
    for p in spec["forbidden_punctuation"]:
        if p in title and p not in ("“”",):
            report.add("warn", "TT-PUNCT", "标题",
                       f"标题含标点「{p}」", evidence=title,
                       fix="少用标点；不要用逗号、冒号、括号堆砌")
    for item in spec["forbidden_patterns"]:
        if re.search(item["pattern"], title):
            report.add("warn", "TT-PATTERN", "标题", item["reason"], evidence=title)
    if re.search(r"[—-]{2,}", title):
        report.add("block", "TT-SUBTITLE", "标题", "标题含副标题", evidence=title,
                   fix="尽量不用副标题")
    # 是否有动词/反差
    has_verb = any(v in title for v in ["出击", "打出", "装进", "解锁", "留", "点燃", "护航",
                                         "绽放", "跃", "聚力", "推出", "写进", "出击", "竞渡"])
    if not has_verb:
        report.add("info", "TT-NOVERB", "标题", "标题未见明显动词",
                   fix="标题公式：动词 + 核心反差/新闻点 + 情绪/意义")


def check_baoti(baoti: str, report: AuditReport):
    spec = RULES["structure"]["baoti"]
    n = cn_len(baoti)
    report.metrics["baoti_chars"] = n
    if n == 0:
        report.add("warn", "BT-NONE", "报题", "未提供报题",
                   fix="报题80-150字：新闻由头 + 核心亮点 + 数据支撑")
        return
    if n < spec["chars"][0]:
        report.add("warn", "BT-SHORT", "报题", f"报题 {n} 字，偏短（{spec['chars'][0]}-{spec['chars'][1]}）",
                   evidence=baoti[:40], fix="补核心数据与亮点")
    elif n > spec["chars"][1]:
        report.add("warn", "BT-LONG", "报题", f"报题 {n} 字，超长（{spec['chars'][0]}-{spec['chars'][1]}）",
                   evidence=baoti[:40], fix="砍掉背景，只留由头+亮点+数据")
    # 数据支撑：阿拉伯数字与中文数字都算。
    # 语料里"第六十四届""三天三夜""七版"都是中文数字，只认 \d 会误报。
    # 不用 [零一二三...]{2,} ——它要求连续两个以上中文数字，"三天三夜"（三被天隔开）
    # 和"七版"（单个七）都不匹配。直接复用 extract_numbers，它能正确提取。
    if not extract_numbers(baoti):
        report.add("warn", "BT-NODATA", "报题", "报题缺数据支撑", evidence=baoti[:40],
                   fix="报题必须有数据：人数/名次/届数/天数/版本数")


# --------------------------------------------------------------------------
# 检查器 8：素材缺口
# --------------------------------------------------------------------------

def detect_gaps(raw_material: str, blocks: Optional[Dict] = None) -> List[Dict]:
    """STEP1 的机器辅助：判断素材缺哪些必要字段。"""
    mat = raw_material or ""
    gaps = []
    checks = [
        ("时间", r"近日|日前|前不久|近期|\d{4}年|\d{1,2}月\d{1,2}日|今年|去年", "采访里没提到具体时间"),
        ("地点", r"[\u4e00-\u9fa5]{2,10}(?:大学|学院|操场|体育馆|礼堂|餐厅|食堂|教学楼|中心|校区|湖|楼)", "采访里没提到具体地点"),
        ("核心数据", r"\d+\s*(?:名|人|个|所|家|支|米|元|万|次|届|%|％)", "采访里没有任何可用数据"),
        ("受访者姓名", r"[\u4e00-\u9fa5]{2,4}(?:·[\u4e00-\u9fa5]{2,6})?\s*(?:表示|说|介绍|老师|同学|院长|部长|主任|教练|经理|师傅)", "受访者姓名可能未采集全"),
        ("活动名称", r"[\u4e00-\u9fa5]{2,12}(?:赛|会|节|展|典礼|仪式|活动|大赛|联赛|锦标赛)", "活动全称不明确"),
    ]
    for field, pat, msg in checks:
        if not re.search(pat, mat):
            gaps.append({"field": field, "message": msg,
                         "prompt": RULES["fact_safety"]["missing_info_prompt"].format(fields=field)})

    # 数字矛盾检测（boxing/canteen 案例的教训）
    contradictions = _detect_number_conflicts(mat)
    for c in contradictions:
        gaps.append({"field": "数字一致性", "message": c["message"],
                     "prompt": f"素材中「{c['subject']}」的说法前后不一致，建议回访确认；成稿中回避该数字。",
                     "evidence": c["evidence"]})

    if blocks:
        for q in blocks.get("quotes", []):
            if not q.get("speaker"):
                gaps.append({"field": "同期声署名",
                             "message": f"职务「{q.get('title','')}」的受访者缺姓名",
                             "prompt": "补采姓名，或成稿中用职务代替（不写名字）"})
    return gaps


def _detect_number_conflicts(text: str) -> List[Dict]:
    """同一主体出现不同数字 → 标记矛盾。例：'两部电梯' vs '通了一部'。"""
    conflicts = []
    pats = [
        (r"电梯", r"(\d+|[二两三])\s*部"),
        (r"队员|选手|参演学生|专项生", r"(\d{2,}|[二三四五六七八九十百千]+)\s*(?:名|人|余)"),
        (r"奖金|经费|金额", r"(\d+(?:\.\d+)?)\s*(?:万|元)"),
    ]
    for subject_pat, num_pat in pats:
        hits = {}
        for m in re.finditer(f"(?:{subject_pat})[^。！？]{{0,30}}?{num_pat}", text):
            subj_m = re.search(subject_pat, m.group(0))
            subj, num = (subj_m.group(0) if subj_m else subject_pat), m.group(1)
            # 单字数字（一/五）多为'一五年级''一个人'之类的干扰，要求数值 >=2
            v = cn_to_int(num)
            if v is None or v < 2:
                continue
            hits.setdefault(subj, set()).add(num)
        for subj, nums in hits.items():
            if len(nums) > 1:
                conflicts.append({
                    "subject": subj,
                    "message": f"「{subj}」出现了 {len(nums)} 个不同数字：{'、'.join(sorted(nums))}",
                    "evidence": f"{subj}: {'/'.join(sorted(nums))}",
                })
    return conflicts


# --------------------------------------------------------------------------
# 检查器 9：新闻网平台
# --------------------------------------------------------------------------

def check_newsnet(text: str, report: AuditReport):
    spec = RULES["newsnet_format"]
    if "武科大网讯" not in text:
        report.add("block", "NN-DIANTOU", "新闻网格式",
                   "缺电头", fix=spec["dian_tou"])
    else:
        m = re.search(r"武科大网讯（通讯员([^）]*)）", text)
        if not m:
            report.add("block", "NN-DIANTOU2", "新闻网格式",
                       "电头格式不对", fix=spec["dian_tou"])
        elif "  " in m.group(1) or "\u3000" in m.group(1):
            report.add("warn", "NN-DIANTOU3", "新闻网格式",
                       "多个通讯员之间应使用半角空格", evidence=m.group(0))

    # 引语内的内容不参与用词检查（引语保真优先）
    narration = re.sub(r"[“\"][^”\"]*[”\"]", "", text)

    # 跳过电头与标题，找正文首段
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    body_paras = [p for p in paras if not p.startswith("武科大网讯") and len(p) > 20]
    first_para = body_paras[0] if body_paras else ""
    if re.match(r"^为了", first_para):
        report.add("block", "NN-LEADOPENER", "新闻网格式",
                   "导语以「为了……」开头", evidence=first_para[:40],
                   fix="改为时间+地点+人物+事件开头，可在段末加'旨在……'")

    for w in ["同学", "学子"]:
        if w in narration:
            report.add("warn", "NN-ADDRESS", "新闻网格式",
                       f"出现泛称「{w}」", fix="学生统一写'班级+姓名'，如'会计2501班张三'；直接引语内可保留")
    for w in ["我们", "大家", "我导"]:
        if w in narration:
            report.add("warn", "NN-SUBJ", "新闻网格式",
                       f"出现主观视角词「{w}」", fix="平衡报道立场，改为'我校''我院'或客观陈述")
    for w in ["我认为", "开心", "愤怒", "极度", "绝对", "愉悦", "！"]:
        if w in narration:
            report.add("warn", "NN-EMO", "新闻网格式",
                       f"出现情绪色彩词/标点「{w}」", fix="用语严谨客观，列数字、摆事实")
    if re.search(r"会前|会中|会后|在.{1,6}环节中", narration):
        report.add("warn", "NN-FLOW", "新闻网格式",
                   "出现流水账词（会前/会中/会后/在……环节中）", fix="改按内容逻辑分段")
    # 排比检测：三段以上结构相同
    if len(body_paras) >= 3:
        heads = [re.sub(r"[，。、；：\s]", "", p)[:4] for p in body_paras]
        if len(set(heads)) == 1:
            report.add("warn", "NN-PARALLEL", "新闻网格式",
                       "疑似排比句（多个段落起首相同）", evidence="、".join(heads[:3]),
                       fix="避免排比，像初中生作文")


# --------------------------------------------------------------------------
# 检查器 10：短视频简介
# --------------------------------------------------------------------------

def check_short_video(text: str, report: AuditReport):
    n = cn_len(text)
    report.metrics["short_chars"] = n
    if n > 120:
        report.add("block", "SV-LONG", "短视频", f"简介 {n} 字，超长（60-120字）",
                   evidence=text[:40], fix="极简，2-4句，切忌长篇大论")
    if "#" not in text:
        report.add("block", "SV-NOTAG", "短视频", "缺话题标签",
                   fix="带 3-5 个 #话题标签")
    if not re.search(r"[？?！!]", text):
        report.add("warn", "SV-NOHOOK", "短视频", "缺问句或高能反差细节",
                   fix="用问句或反差细节吸引点击，如'做实验心慌？打拳击治愈！'")


# --------------------------------------------------------------------------
# 总入口
# --------------------------------------------------------------------------

def audit(draft: Dict, raw_material: str = "", platform: str = "tv_script") -> Dict:
    """
    draft: {
      'title': str,
      'baoti': str,              # 报题，可选
      'lead': str,
      'body': [str, ...],
      'quotes': [{'speaker','title','text','location'}],
      'ending': str,
      'short_video': str,        # 短视频简介，可选
      'newsnet': str,            # 新闻网稿全文，可选
    }
    """
    report = AuditReport(platform=platform)

    title = draft.get("title", "") or ""
    lead = draft.get("lead", "") or ""
    if isinstance(lead, dict):
        lead = lead.get("text", "") or ""
    body = [_blk_text(p) for p in (draft.get("body", []) or [])]
    quotes = draft.get("quotes", []) or []
    ending = draft.get("ending", "") or ""
    if isinstance(ending, dict):
        ending = ending.get("text", "") or ""

    check_title(title, report)
    if draft.get("baoti"):
        check_baoti(draft["baoti"], report)

    if platform == "tv_script":
        check_structure(draft, report, platform)

        full_narration = lead + "\n" + "\n".join(body) + "\n" + ending
        check_banned_words(full_narration, report, location="旁白")
        check_number_traceability(full_narration, raw_material, report, location="旁白")
        check_entity_traceability(full_narration, raw_material, report, location="旁白")
        check_sentence_style(full_narration, report, location="旁白")
        check_action_density(full_narration, report, location="旁白")

        check_quote_fidelity(quotes, raw_material, report)
        # 同期声里的数字也要溯源
        for i, q in enumerate(quotes, 1):
            check_number_traceability(q.get("text", ""), raw_material, report,
                                      location=f"同期声{i}")

    if draft.get("newsnet"):
        check_newsnet(draft["newsnet"], report)
    if draft.get("short_video"):
        check_short_video(draft["short_video"], report)

    # 缺口
    gaps = detect_gaps(raw_material, draft)
    report.metrics["gaps"] = gaps
    for g in gaps:
        report.add("info", "GAP", "素材缺口", g["message"],
                   evidence=g.get("evidence", ""), fix=g["prompt"])

    report.finalize()
    return report.to_dict()


# --------------------------------------------------------------------------
# 语料检索（供 few-shot 与风格参考）
# --------------------------------------------------------------------------

def retrieve_exemplars(query: str, top_k: int = 3) -> List[Dict]:
    """按题材关键词 + 结构特征检索最相似的成稿范例。"""
    q = strip_all(query)
    scored = []
    for s in SCRIPTS["scripts"]:
        score = 0.0
        for tag in s.get("topic_tags", []):
            if strip_all(tag) in q:
                score += 3.0
        if strip_all(s.get("topic", "")) and any(c in q for c in strip_all(s.get("topic", ""))):
            score += 2.0
        # 结构特征词
        feats = {
            "夺冠": ["夺冠", "冠军", "决赛", "夺魁"],
            "破冰": ["不敢", "偏见", "误解", "血腥"],
            "技术": ["技术", "建模", "AI", "研发", "团队"],
            "服务": ["食堂", "服务", "后勤", "关怀", "学生"],
            "文化": ["文化", "诗", "传统", "民俗", "精神"],
            "就业": ["就业", "招聘", "岗位", "企业"],
            "群像": ["团队", "队员", "协会", "学生"],
        }
        for name, kws in feats.items():
            if any(k in q for k in kws):
                score += 0.6
        scored.append((score, s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:top_k]]


def style_card(script: Dict) -> str:
    """把一篇范例压缩成给模型看的风格卡。"""
    lines = [f"【范例】{script['title']}（题材：{script['topic']}）"]
    lines.append(f"导语（{cn_len(script['lead'])}字）：{script['lead']}")
    lines.append(f"导语手法：{script['lead_analysis'].get('why_good','')}")
    for b in script["body"]:
        lines.append(f"{b['role']}：{b['text']}")
        lines.append(f"  手法：{b['craft']}")
    for q in script.get("quotes", [])[:3]:
        lines.append(f"同期声 {q['speaker']}（{q['title']}）：{q['text']}")
        if q.get("cleaning_note"):
            lines.append(f"  处理：{q['cleaning_note']}")
    if script.get("golden_quotes"):
        lines.append("金句：" + " / ".join(script["golden_quotes"]))
    if script.get("negative_sample_note"):
        lines.append(f"⚠️ 反例提示：{script['negative_sample_note']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        # 用语料库里的真实成稿跑一遍，验证引擎不会误报
        boxing = next(s for s in SCRIPTS["scripts"] if s["id"] == "boxing")
        raw = open(os.path.join(CORPUS_DIR, "..", "corpus", "raw_boxing.txt"),
                   encoding="utf-8").read() if os.path.exists(
            os.path.join(CORPUS_DIR, "raw_boxing.txt")) else ""
        draft = {
            "title": boxing["title"], "lead": boxing["lead"],
            "body": [b["text"] for b in boxing["body"]],
            "quotes": [{"speaker": q["speaker"], "title": q["title"], "text": q["text"]}
                       for q in boxing["quotes"]],
            "ending": "",
        }
        r = audit(draft, raw)
        print(json.dumps(r, ensure_ascii=False, indent=2))
