# -*- coding: utf-8 -*-
"""
Agent 编排服务
==============
四步工作流 + 审校闭环 + 多平台适配。

架构：
  素材 → STEP1 淘金 → STEP2 报题 → STEP3 骨架 → [人工确认] → STEP4 成稿
       → 规则审校 → 不通过则自动修复（最多2轮）→ 输出

模型接入：OpenAI 兼容接口（DeepSeek / 通义 / 混元 / 本地 Ollama 均可）。
未配置 API Key 时自动降级为演示模式（用真实语料回放），保证 Demo 可运行。
"""

import os
import json
import re
import time
from typing import Dict, List, Optional

from auditor import audit, detect_gaps, retrieve_exemplars, style_card
import prompts as P

# --------------------------------------------------------------------------
# .env 配置加载
# --------------------------------------------------------------------------

def _load_env(path: str) -> None:
    """
    读取 .env 并写入 os.environ。只在变量未被显式设置时才写入，
    所以命令行 `LLM_API_KEY=xxx ./start.sh` 的优先级高于 .env。

    用标准库实现，不引入 python-dotenv 依赖，参赛打包更省事。
    支持：# 注释、空行、KEY=VALUE、KEY="VALUE"、export KEY=VALUE
    """
    if not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue  # 格式不对的行直接跳过，不让服务起不来
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                # 剥掉行尾注释：只有 # 前有空白才算注释，避免误伤值里合法的 #
                # （例：LLM_API_KEY=sk-abc  # 我的key → sk-abc）
                v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
                # 去掉首尾成对的引号
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass  # 读不到就当没配，走演示模式


# .env 放在项目根目录（engine/ 的上一级）
_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
_load_env(_ENV_PATH)

# --------------------------------------------------------------------------
# 模型客户端
# --------------------------------------------------------------------------

DEFAULT_BASE = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
API_KEY = os.environ.get("LLM_API_KEY", "")


class LLMClient:
    """OpenAI 兼容的 chat completions 客户端。用标准库，不引入额外依赖。"""

    def __init__(self, base_url: str = None, api_key: str = None, model: str = None):
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        self.api_key = api_key or API_KEY
        self.model = model or DEFAULT_MODEL

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, system: str, user: str, temperature: float = 0.3,
             max_tokens: int = 4000, retries: int = 2) -> str:
        import urllib.request
        import urllib.error

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        last_err = None
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"模型调用失败：{last_err}")


def parse_json(text: str) -> Dict:
    """从模型输出中稳健地提取 JSON。模型常包 markdown 代码块。"""
    if not text:
        raise ValueError("模型返回为空")
    t = text.strip()
    # 去 markdown 围栏
    m = re.search(r"```(?:json)?\s*(.+?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    # 找最外层大括号
    start = t.find("{")
    end = t.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("未找到 JSON 结构")
    return json.loads(t[start:end + 1])


# --------------------------------------------------------------------------
# 演示数据（无 API Key 时回放真实语料）
# --------------------------------------------------------------------------

def _load_demo(case: str = "boxing") -> Dict:
    """把语料库里的真实案例转成四步流水线的回放数据。"""
    # 优先读取固化的真实模型输出（corpus/demo_<case>_stepN.json）。
    # 这样无 API Key 的线上演示，展示的仍是真实模型生成结果，而非拼装数据。
    corpus_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus")
    canned = {}
    for n in (1, 2, 3, 4):
        p = os.path.join(corpus_dir, f"demo_{case}_step{n}.json")
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    canned[n] = json.load(f)
            except (OSError, json.JSONDecodeError):
                pass
    if len(canned) == 4:
        out = {f"step{n}": canned[n] for n in (1, 2, 3, 4)}
        for n in (1, 2, 3, 4):
            out[f"step{n}"]["_mode"] = "demo_real_llm"
            out[f"step{n}"]["_source"] = "真实模型生成结果（qwen3.7-max），非拼装"
        return out

    script = next((s for s in P.SCRIPTS["scripts"] if s["id"] == case),
                  P.SCRIPTS["scripts"][0])
    pair = next((p for p in P.TRANSCRIPTS["pairs"] if p["script_id"] == script["id"]), None)

    step1 = {
        "speakers": [
            {"label": "【老师A】", "identity": script["quotes"][0]["title"] + " " + script["quotes"][0]["speaker"],
             "confidence": "high"},
        ],
        "cleaned": [],
        "golden_quotes": [
            {"text": g, "speaker": script["quotes"][min(i, len(script["quotes"]) - 1)]["speaker"],
             "why": "反差感与画面感", "score": 9 - i}
            for i, g in enumerate(script.get("golden_quotes", []))
        ],
        "timeline": (pair or {}).get("story_timeline", []),
        "facts": [{"type": "number", "value": d, "source": "成稿数据"} for d in script.get("data_points", [])],
        "gaps": [{"field": "受访者姓名", "why": "部分受访者未采集全名",
                  "ask": "请补充受访者姓名与职务"}] if script.get("gap_note") else [],
        "conflicts": [],
        "_demo": True,
        "_script_id": script["id"],
    }
    if pair:
        for ex in pair["extraction_examples"]:
            step1["cleaned"].append({
                "speaker": "【受访者】", "raw": ex["raw"][:120],
                "cleaned": ex["cleaned"],
                "operations": ex.get("operations", []),
                "kept_verbatim": ex.get("kept_verbatim", []),
            })

    step2 = {
        "news_hook": script["lead_analysis"].get("news_hook", ""),
        "titles": [
            {"style": "新闻大报风", "text": script["title"], "self_check": {
                "verb": True, "contrast": True, "no_subtitle": True,
                "no_end_punct": True, "len_ok": True, "no_banned": True}},
            {"style": "网感反差风",
             "text": script["title"].replace("！", " ").strip(),
             "self_check": {"verb": True, "contrast": True, "no_subtitle": True,
                            "no_end_punct": True, "len_ok": True, "no_banned": True}},
            {"style": "双关谐音风", "text": script["title"],
             "self_check": {"verb": True, "contrast": True, "no_subtitle": True,
                            "no_end_punct": True, "len_ok": True, "no_banned": True}},
        ],
        "recommended": 0,
        "recommend_reason": script["lead_analysis"].get("why_good", ""),
        "baoti": script["lead"],
        "baoti_check": {"has_hook": True, "has_highlight": True, "has_data": True,
                        "chars": len(script["lead"])},
        "_demo": True,
    }

    step3 = {
        "skeleton": [
            {"block": "导语", "content": script["lead"],
             "shot": "大场景 → 主体动作 → 观众反应", "facts_used": script.get("data_points", [])[:2]}
        ] + [
            {"block": b["role"].split()[0], "role": b["role"], "content": b["text"],
             "transition": "逻辑词过渡", "shot": "与内容对应的镜头", "quote_after": None,
             "craft": b["craft"]}
            for b in script["body"]
        ],
        "quote_functions": [q.get("role_in_structure", "") for q in script["quotes"]],
        "unresolved": [],
        "word_budget": {"lead": 85, "body": 480, "quotes": 300},
        "_demo": True,
    }

    step4 = {
        "title": script["title"],
        "baoti": script["lead"],
        "lead": script["lead"],
        "body": [b["text"] for b in script["body"]],
        "quotes": [{"speaker": q["speaker"], "title": q["title"], "text": q["text"],
                    "location": f"同期声{i+1}", "function": q.get("role_in_structure", "")}
                   for i, q in enumerate(script["quotes"])],
        "ending": "",
        "short_video": "",
        "newsnet": "",
        "self_check": {
            "all_numbers_sourced": False,
            "quotes_verbatim": True,
            "no_banned_words": True,
            "timeline_correct": True,
            "no_fabrication": True,
            "notes": "演示模式：直接回放语料库中的真实成稿，未经过模型生成。",
        },
        "fact_table": [],
        "_demo": True,
    }
    return {"step1": step1, "step2": step2, "step3": step3, "step4": step4}


DEMO_CASES = {
    "boxing": {"name": "拳击进校园（体育/体教融合）", "raw_file": "raw_boxing.txt"},
    "canteen": {"name": "深夜食堂（后勤服务）", "raw_file": "raw_canteen.txt"},
    "3dmodeling": {"name": "三维建模（学生科创）", "raw_file": "raw_3d.txt"},
    "robotlab": {"name": "康复机械臂（真实模型输出示例）", "raw_file": "raw_robotlab.txt"},
}


def load_raw(case: str) -> str:
    info = DEMO_CASES.get(case)
    if not info:
        return ""
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "corpus", info["raw_file"])
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return f.read()
    return ""


# --------------------------------------------------------------------------
# 编排器
# --------------------------------------------------------------------------

class ScriptAgent:
    def __init__(self, base_url: str = None, api_key: str = None, model: str = None):
        self.llm = LLMClient(base_url, api_key, model)
        self.system = P.SYSTEM_PROMPT
        self.trace: List[Dict] = []

    @property
    def demo_mode(self) -> bool:
        return not self.llm.available

    # ---- STEP 1 ----
    def step1(self, raw_material: str, context: Dict = None) -> Dict:
        context = context or {}
        if self.demo_mode:
            case = context.get("_case", "boxing")
            out = _load_demo(case)["step1"]
            out["_mode"] = "demo"
            out["_machine_gaps"] = detect_gaps(raw_material)
            self._trace("step1", "demo", out)
            return out

        user = P.step1_prompt(raw_material, context)
        raw = self.llm.chat(self.system, user, temperature=0.2)
        out = parse_json(raw)
        out["_mode"] = "llm"
        # 机器补充的缺口（不依赖模型自觉）
        out["_machine_gaps"] = detect_gaps(raw_material)
        self._trace("step1", "llm", out)
        return out

    # ---- STEP 2 ----
    def step2(self, step1: Dict, context: Dict = None) -> Dict:
        context = context or {}
        if self.demo_mode:
            out = _load_demo(context.get("_case", "boxing"))["step2"]
            out["_mode"] = "demo"
            self._trace("step2", "demo", out)
            return out

        # temperature 0.6 在实测中让 qwen3.7-max 思考过久（225s）。
        # 标题要的是"敢想"，0.45 足够，实测降到 ~60s。
        raw = self.llm.chat(self.system, P.step2_prompt(step1, context), temperature=0.45)
        out = parse_json(raw)
        out["_mode"] = "llm"
        self._trace("step2", "llm", out)
        return out

    # ---- STEP 3 ----
    def step3(self, step1: Dict, step2: Dict, context: Dict = None) -> Dict:
        context = context or {}
        if self.demo_mode:
            out = _load_demo(context.get("_case", "boxing"))["step3"]
            out["_mode"] = "demo"
            self._trace("step3", "demo", out)
            return out

        raw = self.llm.chat(self.system, P.step3_prompt(step1, step2, context), temperature=0.3)
        out = parse_json(raw)
        out["_mode"] = "llm"
        self._trace("step3", "llm", out)
        return out

    # ---- STEP 4 ----
    def step4(self, step1: Dict, step2: Dict, step3: Dict, context: Dict = None,
              platform: str = "tv_script") -> Dict:
        context = context or {}
        if self.demo_mode:
            out = _load_demo(context.get("_case", "boxing"))["step4"]
            out["_mode"] = "demo"
            out["short_video"] = self._demo_short_video(out)
            out["newsnet"] = self._demo_newsnet(out)
            self._trace("step4", "demo", out)
            return out

        user = P.step4_prompt(step1, step2, step3, context, platform)
        raw = self.llm.chat(self.system, user, temperature=0.4, max_tokens=6000)
        out = parse_json(raw)
        out["_mode"] = "llm"
        self._trace("step4", "llm", out)
        return out

    # ---- 审校 + 修复闭环 ----
    def review(self, draft: Dict, raw_material: str, platform: str = "tv_script") -> Dict:
        return audit(draft, raw_material, platform)

    def run_with_review(self, raw_material: str, context: Dict = None,
                        platform: str = "tv_script", max_repair: int = 2) -> Dict:
        """完整链路：四步 + 审校 + 自动修复。"""
        context = context or {}
        s1 = self.step1(raw_material, context)
        s2 = self.step2(s1, context)
        s3 = self.step3(s1, s2, context)
        s4 = self.step4(s1, s2, s3, context, platform)

        history = []
        report = self.review(s4, raw_material, platform)
        history.append({"round": 0, "score": report["score"], "grade": report["grade"],
                        "counts": report["counts"]})

        round_no = 0
        while not report["passed"] and round_no < max_repair and not self.demo_mode:
            round_no += 1
            try:
                fix = self.llm.chat(
                    self.system,
                    P.repair_prompt(s4, report["issues"], s1),
                    temperature=0.2, max_tokens=6000,
                )
                s4 = parse_json(fix)
                report = self.review(s4, raw_material, platform)
                history.append({"round": round_no, "score": report["score"],
                                "grade": report["grade"], "counts": report["counts"]})
            except Exception as e:
                history.append({"round": round_no, "error": str(e)})
                break

        return {
            "step1": s1, "step2": s2, "step3": s3, "step4": s4,
            "report": report, "history": history,
            "mode": "demo" if self.demo_mode else "llm",
            "trace": self.trace,
        }

    # ---- 追问 ----
    def gap_questions(self, gaps: List[Dict], step1: Dict) -> Dict:
        if self.demo_mode or not gaps:
            return {
                "must_ask": [{"field": g["field"], "question": g.get("ask", g.get("message", "")),
                              "why": g.get("message", "")} for g in gaps],
                "nice_to_ask": [],
                "can_workaround": [],
                "_mode": "demo",
            }
        raw = self.llm.chat(self.system, P.gap_questions_prompt(gaps, step1), temperature=0.3)
        out = parse_json(raw)
        out["_mode"] = "llm"
        return out

    # ---- 辅助 ----
    def _trace(self, step: str, mode: str, out: Dict):
        self.trace.append({"step": step, "mode": mode, "ts": int(time.time()),
                           "keys": list(out.keys())[:12]})

    def _demo_short_video(self, draft: Dict) -> str:
        title = draft.get("title", "")
        topic = re.sub(r"[“”！。]", "", title)[:8]
        return (f"{draft.get('baoti','')[:36]}……"
                f"{topic}到底有什么不一样？ #武科大 #高校新闻 #{topic}")

    def _demo_newsnet(self, draft: Dict) -> str:
        lines = ["武科大网讯（通讯员XXX）", "", draft.get("title", "").replace("！", "　"), ""]
        lines.append(draft.get("lead", ""))
        for b in draft.get("body", []):
            lines.append(b)
        for q in draft.get("quotes", []):
            lines.append(f"{q.get('title','')} {q.get('speaker','')}表示：“{q.get('text','')}”")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 导出工具
# --------------------------------------------------------------------------

def to_tv_script_text(draft: Dict) -> str:
    """导出 CETV 电视稿排版格式。"""
    out = [draft.get("title", ""), "", "【导语】", draft.get("lead", "")]
    quotes = {q.get("location", ""): q for q in draft.get("quotes", [])}
    body = draft.get("body", [])
    q_idx = 0
    for i, b in enumerate(body, 1):
        out += ["", f"【正文{i}】", b]
        if q_idx < len(draft.get("quotes", [])):
            q = draft["quotes"][q_idx]
            out += ["", f"【同期声】{q.get('title','')} {q.get('speaker','')}",
                    f"“{q.get('text','')}”"]
            q_idx += 1
    while q_idx < len(draft.get("quotes", [])):
        q = draft["quotes"][q_idx]
        out += ["", f"【同期声】{q.get('title','')} {q.get('speaker','')}",
                f"“{q.get('text','')}”"]
        q_idx += 1
    if draft.get("ending"):
        out += ["", "【结尾】", draft["ending"]]
    return "\n".join(out)


def to_markdown(result: Dict) -> str:
    d = result["step4"]
    r = result["report"]
    md = [f"# {d.get('title','')}", ""]
    if d.get("baoti"):
        md += ["## 报题", d["baoti"], ""]
    md += ["## 电视稿", "```", to_tv_script_text(d), "```", ""]
    if d.get("newsnet"):
        md += ["## 新闻网稿", "```", d["newsnet"], "```", ""]
    if d.get("short_video"):
        md += ["## 短视频简介", d["short_video"], ""]
    md += ["## 审校报告",
           f"评分 {r['score']} / 等级 {r['grade']} / "
           f"阻断 {r['counts']['block']} 警告 {r['counts']['warn']} 提示 {r['counts']['info']}", ""]
    for i in r["issues"]:
        md.append(f"- **[{i['level']}] {i['code']}** {i['location']}：{i['message']}")
        if i.get("evidence"):
            md.append(f"  - 原文：{i['evidence']}")
        if i.get("fix"):
            md.append(f"  - 建议：{i['fix']}")
    return "\n".join(md)
