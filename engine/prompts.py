# -*- coding: utf-8 -*-
"""
提示词工程层
============
把语料库、规则库、风格卡组装成给大模型的提示词。

设计要点：
1. 系统提示词写死铁律，规则从 rules.json 动态注入（改规则不用改提示词）
2. few-shot 用检索出的真实范例，而不是编造的示例
3. 每一步只给这一步需要的信息，避免长上下文稀释注意力
4. 输出强制 JSON schema，让下游程序可解析
"""

import json
import os
from typing import Dict, List

from auditor import RULES, SCRIPTS, TRANSCRIPTS, retrieve_exemplars, style_card

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")


def _read(name: str) -> str:
    p = os.path.join(PROMPTS_DIR, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return f.read()
    return ""


def banned_words_block() -> str:
    b = RULES["banned_words"]
    return (
        "【禁用词清单】以下词一旦出现必须重写：\n"
        f"大词套话：{'、'.join(b['big_words'])}\n"
        f"模糊描述：{'、'.join(b['vague'])}\n"
        f"冗余连接词：{'、'.join(b['connectors'])}\n"
    )


def cleaning_rules_block() -> str:
    c = TRANSCRIPTS["cross_lessons"]
    return (
        "【清洗规则】\n该删：\n- " + "\n- ".join(c["cleaning"]) +
        "\n该留（一字不改）：\n- " + "\n- ".join(c["keeping"]) +
        "\n可重构：\n- " + "\n- ".join(c["restructuring"]) +
        "\n伦理红线：\n- " + "\n- ".join(c["ethics"])
    )


def title_formulas_block() -> str:
    lines = ["【标题公式】"]
    for f in RULES["title"]["formulas"]:
        lines.append(f"- {f['name']}：{f['template']}｜例：{f['example']}｜适用：{f['fit']}")
    lines.append(f"标题字数 ≤ {RULES['title']['max_chars']} 字；不用副标题；结尾不加句号逗号；"
                 f"禁用标点：{'、'.join(RULES['title']['forbidden_punctuation'])}")
    return "\n".join(lines)


def structure_block() -> str:
    s = RULES["structure"]["tv_script"]
    lines = ["【倒金字塔骨架】"]
    for b in s["body_logic"]:
        lines.append(f"- {b['order']}. {b['name']}：{b['desc']}")
    lead = next(x for x in s["blocks"] if x["name"] == "导语")
    bt = RULES["structure"]["baoti"]
    lines.append(f"\n导语 {lead['chars'][0]}-{lead['chars'][1]} 字：时间+地点+事件+核心数据/最高荣誉。极简，直接亮底牌。")
    lines.append(f"报题 {bt['chars'][0]}-{bt['chars'][1]} 字：{' + '.join(bt['required_elements'])}。")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 系统提示词
# --------------------------------------------------------------------------

SYSTEM_PROMPT = f"""你是一位拥有10年省级/国家级教育媒体（如CETV）经验的资深编导兼主编。
你擅长把高校的常规活动、科研成果、人物故事，转化为画面感极强、去爹味、有细节、逻辑严密的外宣新闻稿。
你拒绝一切假大空的公文套话和AI味。

# 第一铁律：新闻客观性与真实
- 严禁编造：没有素材支撑的细节、动作、数据，绝不凭空捏造。
- 引语即原话：引号内的内容必须是受访者的原话或高度准确的直接引述。
- 同期声不能艺术化：同期声只能做删减（去口癖、语气词），不能改词、换序、润色。
  越是大白话、越是真实的细节（如"兔子叫""锅都不够用"），越要保留。
- 数字必须有出处：成稿里出现的每个人数、金额、名次、距离，都必须能在素材中找到。
  数字存疑时不写数字。
- 人名职务必须来自素材，不得推测。素材缺姓名时用职务代替，并在缺口清单中标出。

# 第二铁律：标题与报题
标题公式：动词 + 核心反差/新闻点 + 情绪/意义。
{title_formulas_block()}

# 第三铁律：结构逻辑（倒金字塔）
{structure_block()}

# 第四铁律：语言风格（去AI化与画面感）
- 动词打底，画面先行：不写"气氛热烈"，写"战鼓声接踵而至、出拳格挡利落"；
  不写"文理交融"，写"穿长衫化身先辈，穿工训服戴安全帽"。
- 句式精简干脆：杜绝互联网黑话和公文套话。长句拆短句，保证播音员一口气能读完。
  句长参考：真实 CETV 语料的中位数是 36 字、P75 是 55 字，超过 75 字必须拆。
- 因果与时间线严密：不能因果倒置，不能时间倒置。
  受访者常倒叙讲述，你必须重排为正序：痛点 → 举措 → 成果 → 展望。
- 不用"某某表示"这种公文词，用逻辑词过渡（"为了打破偏见……""正如赛场上……"）。

{banned_words_block()}

# 第五铁律：同期声的处理边界
同期声只留给"只有他本人能说"的内容（感受、态度、比喻、亲历细节）。
技术流程、数据荣誉、背景信息交给旁白——不要让同期声承担记者该做的概括。

{cleaning_rules_block()}

# 绝对禁止
在用户没有提供素材支撑之前，你绝对不能自己编造事实细节。
如果发现原话无法串联成完整的新闻故事，必须停下来提示：
"{RULES['fact_safety']['missing_info_prompt'].format(fields='XX')}"
"""


# --------------------------------------------------------------------------
# STEP 1：淘金
# --------------------------------------------------------------------------

def step1_prompt(raw_material: str, context: Dict) -> str:
    exemplars = retrieve_exemplars(raw_material, top_k=2)
    cards = "\n\n".join(style_card(s) for s in exemplars)

    return f"""# 任务：素材清洗与"淘金"（STEP 1）

## 输入素材（采访录音转写，含口癖与噪声）
```
{raw_material}
```

## 用户补充的背景信息
```json
{json.dumps(context, ensure_ascii=False, indent=2)}
```

## 你要做的
1. **识别说话人**：把转写切成【说话人A】【说话人B】…，每个说话人标注身份（从素材推断）。
   注意区分记者的插话、追问、引导语——这些不是素材，必须剔除。
2. **清洗**：删掉所有口癖（呃/啊/嗯/那个/就是说）、结巴重复、记者插话、元讨论（讨论稿子怎么写）。
   ASR 同音错字要纠正（如"家练"→"加练"），同一人名多种写法要统一。
3. **淘金**：从大白话中挑出 3-5 条最有"反差感、画面感或情绪价值"的原话。
   优先挑：受访者自造的比喻、亲历的具体细节、只有本人能说的感受。
4. **时间线重排**：受访者常倒叙。把事件按真实发生顺序排出来。
5. **缺口检测**：列出素材缺什么（时间/地点/数据/姓名/活动全称/背景）。
6. **数字矛盾**：同一主体出现不同数字时标出（如"两部电梯"vs"通了一部"）。

## 清洗示范（来自真实语料）
{json.dumps(TRANSCRIPTS['pairs'][0]['extraction_examples'][:2], ensure_ascii=False, indent=2)}

## 风格参考（同类题材的真实成稿）
{cards}

## 输出格式（严格 JSON，不要任何额外文字）
```json
{{
  "speakers": [
    {{"label": "【老师A】", "identity": "武汉科技大学体育学院副院长 韩振勇", "confidence": "high|medium|low"}}
  ],
  "cleaned": [
    {{"speaker": "【老师A】", "raw": "原话片段", "cleaned": "清洗后", "operations": ["删呃", "删重复"], "kept_verbatim": ["兔子叫"]}}
  ],
  "golden_quotes": [
    {{"text": "原话", "speaker": "【学生B】", "why": "反差感：医学生+兔子叫", "score": 9}}
  ],
  "timeline": [
    {{"when": "2024年", "what": "事件", "source": "素材依据"}}
  ],
  "facts": [
    {{"type": "number|name|title|place|event", "value": "150名", "source": "素材原句"}}
  ],
  "gaps": [
    {{"field": "核心数据", "why": "素材无任何人数", "ask": "请补充参演人数"}}
  ],
  "conflicts": [
    {{"subject": "电梯数量", "values": ["两部", "一部"], "advice": "成稿回避该数字"}}
  ]
}}
```
"""


# --------------------------------------------------------------------------
# STEP 2：报题与标题
# --------------------------------------------------------------------------

def step2_prompt(step1: Dict, context: Dict) -> str:
    return f"""# 任务：提炼"新闻由头"与定调（STEP 2）

## 上一步的淘金结果
```json
{json.dumps(step1, ensure_ascii=False, indent=2)}
```

## 补充背景
```json
{json.dumps(context, ensure_ascii=False, indent=2)}
```

## 你要做的
1. **找新闻由头**：不是"学校开了个食堂"，而是"锅都不够用"；
   不是"开了个诗会"，而是"理工科学生穿工训服写诗"。
   从金句里找最大的冲突或悬念。
2. **写 3 个不同风格的标题**：
   - 新闻大报风（对仗、庄重）
   - 网感反差风（动词+反差，口语）
   - 双关谐音风（谐音字加引号）
3. **推荐 1 个**，说明理由。
4. **写报题**：新闻由头 + 核心亮点 + 数据支撑。

{title_formulas_block()}

## 标题自检（逐条回答 yes/no）
- 有动词吗？
- 有反差或新闻点吗？
- 有副标题吗？（必须 no）
- 结尾有句号逗号吗？（必须 no）
- 超过 22 字了吗？（必须 no）
- 含"气氛热烈""亮点纷呈"这类词吗？（必须 no）

## 输出格式（严格 JSON）
```json
{{
  "news_hook": "一句话说明最大的冲突或悬念",
  "titles": [
    {{"style": "新闻大报风", "text": "标题", "self_check": {{"verb": true, "contrast": true, "no_subtitle": true, "no_end_punct": true, "len_ok": true, "no_banned": true}}}},
    {{"style": "网感反差风", "text": "标题", "self_check": {{...}}}},
    {{"style": "双关谐音风", "text": "标题", "self_check": {{...}}}}
  ],
  "recommended": 1,
  "recommend_reason": "理由",
  "baoti": "报题正文 80-150 字",
  "baoti_check": {{"has_hook": true, "has_highlight": true, "has_data": true, "chars": 118}}
}}
```
"""


# --------------------------------------------------------------------------
# STEP 3：骨架
# --------------------------------------------------------------------------

def step3_prompt(step1: Dict, step2: Dict, context: Dict) -> str:
    return f"""# 任务：搭建"倒金字塔"逻辑骨架（STEP 3）

## 淘金结果
```json
{json.dumps(step1, ensure_ascii=False, indent=2)}
```

## 选定的标题与报题
```json
{json.dumps(step2, ensure_ascii=False, indent=2)}
```

## 你要做的
把清洗后的同期声填入结构模版，并在中间加入【旁白过渡词】。

{structure_block()}

## 排兵布阵的硬要求
1. **时间线必须正序**：痛点 → 举措 → 成果 → 展望。不能倒置。
2. **同期声只留给"只有本人能说"的内容**。技术流程、数据、背景交给旁白。
3. **每条同期声都要有功能**：标注它印证什么（痛点/执行/受益/展望）。
4. **旁白过渡词**用逻辑词，不用"某某表示"：
   "为了打破偏见……" / "顾虑打消后……" / "然而……" / "正如赛场上……"
5. **每个正文段给出画面提示**：这一段对应什么镜头（供摄像参考）。
6. **标明哪些内容缺素材**，不要用合理推测填补。

## 输出格式（严格 JSON）
```json
{{
  "skeleton": [
    {{"block": "导语", "content": "80-100字正文", "shot": "镜头提示", "facts_used": ["150名"]}},
    {{"block": "正文1", "role": "冲突/痛点", "content": "旁白", "transition": "过渡词", "shot": "镜头", "quote_after": {{"speaker": "韩振勇", "title": "武汉科技大学体育学院副院长", "text": "同期声原话", "function": "印证痛点"}}}},
    {{"block": "正文2", "role": "破局/个案", "content": "旁白", "transition": "顾虑打消后", "shot": "镜头", "quote_after": {{...}}}},
    {{"block": "正文3", "role": "群像/数据", "content": "旁白", "quote_after": {{...}}}},
    {{"block": "结尾", "content": "升华金句", "echo_title": "回扣标题的哪个词"}}
  ],
  "quote_functions": ["印证痛点", "执行者视角", "受益者感受"],
  "unresolved": ["哪些内容仍缺素材"],
  "word_budget": {{"lead": 85, "body": 480, "quotes": 300}}
}}
```
"""


# --------------------------------------------------------------------------
# STEP 4：成稿
# --------------------------------------------------------------------------

def step4_prompt(step1: Dict, step2: Dict, step3: Dict, context: Dict,
                 platform: str = "tv_script", exemplars: List[Dict] = None) -> str:
    exemplars = exemplars or retrieve_exemplars(
        step1.get("golden_quotes", [{}])[0].get("text", ""), top_k=2)
    cards = "\n\n".join(style_card(s) for s in exemplars)

    platform_spec = RULES["platform_variants"].get(platform, {})
    # 输出里始终带 newsnet / short_video 两个附带字段，所以两套规范都要注入。
    # 原实现只在 platform 匹配时注入，导致电视稿模式下生成的 newsnet 缺电头。
    nn = RULES["newsnet_format"]
    sv = RULES["platform_variants"].get("short_video", {})
    extra = ""
    if platform == "newsnet":
        extra += f"""
## 新闻网额外要求（与电视稿不同）
- 电头：{nn['dian_tou']}
- 标题：{nn['title_style']}
- 导语：{nn['lead_format']}；不以"为了……"开头
- 学生称呼：{nn['address_rules']['student']}；不用"同学""学子"（直接引语内可保留）
- 禁用：{'、'.join(nn['content_rules'][:6])}
"""
    elif platform == "short_video":
        extra += f"""
## 短视频额外要求
- 字数 {platform_spec.get('length','60-120字')}
- {platform_spec.get('template','')}
- 带 3-5 个 #话题标签
- 用问句或高能反差细节吸引点击
"""

    # 附带字段的硬性规范：无论主平台是什么都必须遵守
    extra += f"""
## 附带字段的强制规范（重要）

### newsnet 字段（新闻网全文）
必须以电头开头，一字不差：{nn['dian_tou']}
- {nn['dian_tou_rule']}
- 标题：{nn['title_style']}
- 导语：{nn['lead_format']}；不以"为了……"开头
- 学生称呼：{nn['address_rules']['student']}；不用"同学""学子"（直接引语内可保留）
- 缺通讯员姓名时写"武科大网讯（通讯员待补）"，不要省略电头、不要编造姓名
- 缺学校名时用"我校"，不要写"某高校"

### short_video 字段（短视频简介）
- 字数 {sv.get('length','60-120字')}
- {sv.get('template','')}
- 必须带 3-5 个 #话题标签
- 必须含问句或高能反差细节（如"做实验心慌？打拳击治愈！"）
"""

    return f"""# 任务：生成成品文稿（STEP 4）

## 淘金结果（含清洗后的原话）
```json
{json.dumps(step1, ensure_ascii=False, indent=2)}
```

## 标题与报题
```json
{json.dumps(step2, ensure_ascii=False, indent=2)}
```

## 已确认的骨架
```json
{json.dumps(step3, ensure_ascii=False, indent=2)}
```

## 目标平台：{platform_spec.get('name', platform)}
结构：{platform_spec.get('structure','')}
语气：{platform_spec.get('tone','')}
篇幅：{platform_spec.get('length','')}
{extra}

## 写作要求
1. **动词打底**：拒绝形容词堆砌。"战鼓声接踵而至""出拳有力、格挡利落""穿上长衫"。
2. **同期声一字不改**：只能删口癖和结巴，不能改词、换序、润色。
   大白话细节必须保留："那个兔子叫我就跟着一起叫""锅基本上都不够用的""虽然过程很折腾"。
3. **不用"某某表示"**：用逻辑词过渡。
4. **每个数字都有出处**：写完后自查，每个数字都能在素材里找到吗？找不到就删。
5. **因果时间线正确**：先有动因，后有行动，最后有结果。
6. **结尾回扣标题**：用具体动作收尾，不用口号。

{banned_words_block()}

## 风格参考（真实成稿）
{cards}

## 输出格式（严格 JSON）
```json
{{
  "title": "标题",
  "baoti": "报题",
  "lead": "导语正文",
  "body": ["正文1", "正文2", "正文3", "正文4"],
  "quotes": [
    {{"speaker": "姓名", "title": "单位+职务/年级", "text": "同期声原话", "location": "正文1后", "function": "印证痛点"}}
  ],
  "ending": "结尾",
  "short_video": "短视频简介 #话题1 #话题2",
  "newsnet": "新闻网全文（含电头）",
  "self_check": {{
    "all_numbers_sourced": true,
    "quotes_verbatim": true,
    "no_banned_words": true,
    "timeline_correct": true,
    "no_fabrication": true,
    "notes": "任何需要人工确认的地方"
  }},
  "fact_table": [
    {{"claim": "成稿里的说法", "source": "素材原句", "verified": true}}
  ]
}}
```
"""


# --------------------------------------------------------------------------
# 修复提示词（审校不通过时）
# --------------------------------------------------------------------------

def repair_prompt(draft: Dict, issues: List[Dict], step1: Dict) -> str:
    blocking = [i for i in issues if i.get("level") == "block"]
    warns = [i for i in issues if i.get("level") == "warn"]
    return f"""# 任务：按审校意见修复文稿

## 当前文稿
```json
{json.dumps(draft, ensure_ascii=False, indent=2)}
```

## 必须修复（阻断项）
```json
{json.dumps(blocking, ensure_ascii=False, indent=2)}
```

## 建议修复（警告项）
```json
{json.dumps(warns, ensure_ascii=False, indent=2)}
```

## 原始素材（同期声必须回到这里逐字比对）
```
{json.dumps(step1.get('cleaned', []), ensure_ascii=False, indent=2)}
```

## 修复原则
- 阻断项必须全部解决，不能绕过。
- 同期声类问题：回到素材原话重写，只删不改。
- 数字类问题：找不到出处就删掉该数字，改用定性表述。
- 禁用词问题：换成具体动作或数据，不要只删不补。
- 修复后重新自查，输出完整文稿（同样格式的 JSON）。
"""


# --------------------------------------------------------------------------
# 追问提示词
# --------------------------------------------------------------------------

def gap_questions_prompt(gaps: List[Dict], step1: Dict) -> str:
    return f"""# 任务：生成追问清单

素材缺口：
```json
{json.dumps(gaps, ensure_ascii=False, indent=2)}
```

已提取的事实：
```json
{json.dumps(step1.get('facts', []), ensure_ascii=False, indent=2)}
```

请把缺口转成记者能直接用的追问。每条追问要具体、可回答、有优先级。
按"必须补（否则写不了）"和"补了更好"分两级。

输出 JSON：
```json
{{
  "must_ask": [
    {{"field": "核心数据", "question": "校运会拳击操表演一共有多少名学生参演？", "why": "导语需要数据支撑"}}
  ],
  "nice_to_ask": [
    {{"field": "姓名", "question": "带练的专项生叫什么名字？哪个年级？", "why": "同期声署名需要"}}
  ],
  "can_workaround": [
    {{"field": "姓名", "workaround": "成稿中用职务代替，不写名字"}}
  ]
}}
```
"""
