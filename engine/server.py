# -*- coding: utf-8 -*-
"""FastAPI 服务：给前端工作台提供 API。"""

import os
import json
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import ScriptAgent, load_raw, DEMO_CASES, to_tv_script_text, to_markdown
from auditor import audit, detect_gaps, retrieve_exemplars, style_card, RULES, SCRIPTS, TRANSCRIPTS

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(BASE, "web")

app = FastAPI(title="CETV 高校外宣文稿 Agent", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# 会话级状态（演示用，单机单用户）
STATE: Dict = {"agent": ScriptAgent(), "raw": "", "context": {}, "result": None}


class LLMConfig(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


class Step1Req(BaseModel):
    raw_material: str
    context: Dict = Field(default_factory=dict)
    case: Optional[str] = None


class StepReq(BaseModel):
    step1: Dict
    step2: Optional[Dict] = None
    step3: Optional[Dict] = None
    context: Dict = Field(default_factory=dict)
    platform: str = "tv_script"
    case: Optional[str] = None
    raw_material: Optional[str] = None

    def ctx(self) -> Dict:
        """统一案例透传：step1 用 case 字段，step2~4 历史上用 context._case，
        这里两条路都收下，避免演示模式串案例。"""
        c = dict(self.context or {})
        if self.case:
            c["_case"] = self.case
        return c


class AuditReq(BaseModel):
    draft: Dict
    raw_material: str = ""
    platform: str = "tv_script"


class GapReq(BaseModel):
    gaps: List[Dict]
    step1: Dict


@app.get("/api/health")
def health():
    a: ScriptAgent = STATE["agent"]
    return {
        "ok": True,
        "mode": "demo" if a.demo_mode else "llm",
        "model": a.llm.model,
        "base_url": a.llm.base_url,
        "corpus": {
            "scripts": len(SCRIPTS["scripts"]),
            "transcript_pairs": len(TRANSCRIPTS["pairs"]),
            "banned_words": sum(len(v) for k, v in RULES["banned_words"].items() if not k.startswith("_")),
        },
    }


@app.post("/api/config")
def set_config(cfg: LLMConfig):
    STATE["agent"] = ScriptAgent(cfg.base_url, cfg.api_key, cfg.model)
    a = STATE["agent"]
    return {"ok": True, "mode": "demo" if a.demo_mode else "llm", "model": a.llm.model}


@app.get("/api/demo-cases")
def demo_cases():
    out = []
    for k, v in DEMO_CASES.items():
        raw = load_raw(k)
        out.append({"id": k, "name": v["name"], "chars": len(raw),
                    "preview": raw[:120]})
    return out


@app.get("/api/demo-case/{case}")
def demo_case(case: str):
    if case not in DEMO_CASES:
        raise HTTPException(404, "未知案例")
    return {"id": case, "raw": load_raw(case)}


@app.get("/api/corpus")
def corpus():
    return {
        "scripts": [
            {"id": s["id"], "title": s["title"], "topic": s["topic"],
             "tags": s.get("topic_tags", []),
             "golden_quotes": s.get("golden_quotes", []),
             "data_points": s.get("data_points", []),
             "lead": s["lead"], "lead_analysis": s["lead_analysis"],
             "body": s["body"], "quotes": s["quotes"],
             "negative_note": s.get("negative_sample_note"),
             "ethics_note": s.get("journalistic_ethics_note")}
            for s in SCRIPTS["scripts"]
        ],
        "rules": {
            "banned": RULES["banned_words"],
            "sentence": RULES["sentence_level"],
            "title": RULES["title"],
            "structure": RULES["structure"],
            "quote_fidelity": RULES["quote_fidelity"],
            "fact_safety": RULES["fact_safety"],
            "newsnet": RULES["newsnet_format"],
            "platforms": RULES["platform_variants"],
        },
        "lessons": TRANSCRIPTS["cross_lessons"],
        "pairs": [
            {"id": p["id"], "script_id": p["script_id"], "raw_file": p["raw_file"],
             "noise_types": p["raw_noise_types"],
             "extraction_examples": p["extraction_examples"],
             "asr_corrections": p.get("asr_corrections", []),
             "timeline": p.get("story_timeline", []),
             "ethics": p.get("reporter_ethics_gem"),
             "timeline_lesson": p.get("timeline_lesson")}
            for p in TRANSCRIPTS["pairs"]
        ],
    }


@app.post("/api/step1")
def api_step1(req: Step1Req):
    a: ScriptAgent = STATE["agent"]
    ctx = dict(req.context)
    if req.case:
        ctx["_case"] = req.case
    STATE["raw"] = req.raw_material
    STATE["context"] = ctx
    try:
        out = a.step1(req.raw_material, ctx)
    except Exception as e:
        raise HTTPException(500, f"STEP1 失败：{e}")
    return out


@app.post("/api/step2")
def api_step2(req: StepReq):
    a: ScriptAgent = STATE["agent"]
    try:
        return a.step2(req.step1, req.ctx())
    except Exception as e:
        raise HTTPException(500, f"STEP2 失败：{e}")


@app.post("/api/step3")
def api_step3(req: StepReq):
    a: ScriptAgent = STATE["agent"]
    try:
        return a.step3(req.step1, req.step2 or {}, req.ctx())
    except Exception as e:
        raise HTTPException(500, f"STEP3 失败：{e}")


@app.post("/api/step4")
def api_step4(req: StepReq):
    a: ScriptAgent = STATE["agent"]
    try:
        out = a.step4(req.step1, req.step2 or {}, req.step3 or {}, req.ctx(), req.platform)
        # 优先用请求里带来的素材：会话状态在刷新页面/重启后会丢，
        # 那会让审校拿空素材比对，把所有数字误报成"未溯源"。
        raw = req.raw_material or STATE["raw"] or ""
        report = a.review(out, raw, req.platform)
        STATE["result"] = {"step1": req.step1, "step2": req.step2,
                           "step3": req.step3, "step4": out, "report": report}
        return {"draft": out, "report": report}
    except Exception as e:
        raise HTTPException(500, f"STEP4 失败：{e}")


@app.post("/api/audit")
def api_audit(req: AuditReq):
    return audit(req.draft, req.raw_material, req.platform)


@app.post("/api/gaps")
def api_gaps(req: GapReq):
    a: ScriptAgent = STATE["agent"]
    try:
        return a.gap_questions(req.gaps, req.step1)
    except Exception as e:
        raise HTTPException(500, f"追问生成失败：{e}")


@app.post("/api/gaps/detect")
def api_gaps_detect(req: Step1Req):
    return {"gaps": detect_gaps(req.raw_material)}


@app.get("/api/exemplars")
def api_exemplars(q: str = "", k: int = 3):
    ex = retrieve_exemplars(q, k)
    return [{"id": s["id"], "title": s["title"], "topic": s["topic"],
             "card": style_card(s)} for s in ex]


@app.get("/api/export/{fmt}")
def api_export(fmt: str):
    res = STATE.get("result")
    if not res:
        raise HTTPException(400, "还没有生成结果")
    if fmt == "tv":
        return {"filename": "cetv_script.txt",
                "content": to_tv_script_text(res["step4"])}
    if fmt == "md":
        return {"filename": "cetv_script.md", "content": to_markdown(res)}
    if fmt == "json":
        return {"filename": "cetv_result.json",
                "content": json.dumps(res, ensure_ascii=False, indent=2)}
    raise HTTPException(400, "未知格式")


@app.get("/api/system-prompt")
def api_system_prompt():
    import prompts as P
    return {"system": P.SYSTEM_PROMPT}


if os.path.isdir(WEB):
    app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    p = os.path.join(WEB, "index.html")
    if os.path.exists(p):
        return FileResponse(p)
    return JSONResponse({"msg": "前端未构建"})


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8848"))
    uvicorn.run(app, host="0.0.0.0", port=port)
