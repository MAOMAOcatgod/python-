# -*- coding: utf-8 -*-
"""
城市地图 → 路网识别 → 汉密尔顿路径 / 回路    网站后端（Flask）

接口
  GET  /                 页面
  GET  /api/health       健康检查
  GET  /api/samples      内置示例列表
  GET  /api/demo         直接跑内置示例图：?name=grid|deadend|night|tile|campus
  POST /api/analyze      上传图片 → 识别路网（multipart/form-data）
  POST /api/solve        对最近一次识别的图求解（JSON）

所有接口返回 {"ok": bool, ...}；失败时带 error 字段和 4xx 状态码。
"""
from __future__ import annotations

import base64
import os
import time
import uuid

import numpy as np
from flask import Flask, jsonify, render_template, request

from core import DEFAULTS, graph as gmod, hamilton, pixelgraph
from core import analyze_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_V = "v20-20261207"          # 改了前端资源就改这个，避免浏览器吃旧缓存
STORE_LIMIT = 12                 # 内存里最多留几份识别结果
MAX_UPLOAD_MB = 24

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

# 示例图 + 各自的识别参数覆盖（示例是造出来的，参数可以给得激进一点）
SAMPLES = {
    "grid": ("demo_grid.png", {}),
    "deadend": ("demo_deadend.png", {}),
    "night": ("demo_night.png", {}),
}

STORE: dict[str, dict] = {}

# 每种图型一套推荐参数：界面上只选图型，细节由这里兜住
TYPE_PRESETS = {
    "line":  {"close_k": 3, "min_comp_px": 150, "spur_len": 12, "snap": 9.0,  "short_edge": 0.0,  "border_trim": 0.0},
    "tile":  {"close_k": 9, "min_comp_px": 400, "spur_len": 28, "snap": 14.0, "short_edge": 0.0,  "border_trim": 10.0},
    "white": {"close_k": 3, "min_comp_px": 150, "spur_len": 12, "snap": 8.0,  "short_edge": 60.0, "border_trim": 6.0},
    "color": {"close_k": 3, "min_comp_px": 60,  "spur_len": 14, "snap": 8.0,  "short_edge": 0.0,  "border_trim": 0.0},
}


# --------------------------------------------------------------------------- 参数
def _num(form, key, default, cast=float):
    raw = form.get(key)
    if raw is None or raw == "":
        return default
    try:
        return cast(float(raw))
    except (TypeError, ValueError):
        return default


def _analyze_params(form) -> dict:
    """表单 → 识别参数。先看图型套预设，再让显式传参覆盖（API 直接调用时用得上）"""
    itype = (form.get("image_type") or DEFAULTS["image_type"]).lower()
    p = dict(DEFAULTS)
    p["image_type"] = itype
    p.update(TYPE_PRESETS.get(itype, {}))
    p.update({
        "max_side": int(_num(form, "max_side", DEFAULTS["max_side"])),
        "polarity": (form.get("polarity") or DEFAULTS["polarity"]).lower(),
        "close_k": int(_num(form, "close_k", p["close_k"])),
        "spur_len": int(_num(form, "spur_len", p["spur_len"])),
        "min_comp_px": int(_num(form, "min_comp_px", p["min_comp_px"])),
        "snap": _num(form, "snap", p["snap"]),
        "max_nodes": int(_num(form, "max_nodes", DEFAULTS["max_nodes"])),
        "short_edge": _num(form, "short_edge", p["short_edge"]),
        "gap_bridge": _num(form, "gap_bridge", p.get("gap_bridge", DEFAULTS["gap_bridge"])),
        "border_trim": _num(form, "border_trim", p.get("border_trim", DEFAULTS["border_trim"])),
        "white_delta": int(_num(form, "white_delta", DEFAULTS["white_delta"])),
        "color_bridge": _num(form, "color_bridge", DEFAULTS["color_bridge"]),
        "tile_thresh": _num(form, "tile_thresh", DEFAULTS["tile_thresh"]),
        "tile_window": int(_num(form, "tile_window", DEFAULTS["tile_window"])),
        "keep_largest": (form.get("keep_largest", "1") in ("1", "true", "on")),
    })
    return p


def _want_auto_nodes() -> bool:
    """默认不让后端自动布点：路只画出来，路口由用户自己点。传 auto_nodes=1 才恢复自动布点。"""
    return (request.args.get("auto_nodes") or request.form.get("auto_nodes")
            or "0").lower() in ("1", "true", "on", "yes")


# --------------------------------------------------------------------------- 存取
def _register(result: dict) -> str:
    """把一次识别结果存进内存，返回 token 供求解复用"""
    token = uuid.uuid4().hex[:16]
    adj = gmod.build_adj(len(result["nodes"]), result["edges"])
    STORE[token] = {
        "nodes": result["nodes"],
        "edges": result["edges"],
        "adj": adj,
        "diag": gmod.diagnose(len(result["nodes"]), adj),
        "meta": result["meta"],
        "skel": result.get("_skel"),
        "roads": result.get("roads") or [],
        "points": [],
        "at": time.time(),
    }
    while len(STORE) > STORE_LIMIT:                 # 简单的先进先出淘汰
        STORE.pop(next(iter(STORE)))
    return token


def _coverage_hint(nodes: list, meta: dict):
    """只在图面一小角认出道路 → 提示算法可能选错了"""
    if not nodes or not meta.get("width"):
        return None
    xs = [n["x"] for n in nodes]
    ys = [n["y"] for n in nodes]
    area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    frac = area / float(meta["width"] * meta["height"])
    if frac < 0.25:
        return (f"只在图面 {int(frac * 100)}% 的范围里认出了道路，通常是算法和这张图不匹配；"
                "把「图像类型」切到「自动」再试一次")
    return None


def _payload(token: str, result: dict, with_nodes: bool = True, **extra):
    """默认按"用户自己点路口"返回：只给道路折线，结点为空。"""
    body = {
        "ok": True,
        "token": token,
        "nodes": result["nodes"] if with_nodes else [],
        "edges": result["edges"] if with_nodes else [],
        "meta": result["meta"],
        "diag": STORE[token]["diag"] if with_nodes else gmod.diagnose(0, {}),
        "roads": STORE[token].get("roads") or [],
        "points": STORE[token].get("points") or [],
        "auto_nodes": len(result["nodes"]),
        "user_nodes": with_nodes,
    }
    body.update(extra)
    return jsonify(body)


# --------------------------------------------------------------------------- 路由
@app.get("/")
def index():
    return render_template("index.html", asset_v=ASSET_V)


@app.get("/api/health")
def api_health():
    return jsonify(ok=True, app="city-hamilton", version="2.0", samples=list(SAMPLES))


@app.after_request
def _no_store(resp):
    """接口结果不缓存：改了示例图 / 参数后刷新就能看到，不用清浏览器缓存"""
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/samples")
def api_samples():
    """示例列表（顺带告诉前端每张示例适合哪种图）"""
    return jsonify(ok=True, samples=[
        {"name": k, "hint": (v[1].get("image_type") or "自动")} for k, v in SAMPLES.items()
    ])


@app.get("/api/demo")
def api_demo():
    name = (request.args.get("name") or "grid").lower()
    fname, overrides = SAMPLES.get(name, SAMPLES["grid"])
    path = os.path.join(BASE_DIR, "samples", fname)
    if not os.path.exists(path):
        return jsonify(ok=False, error="示例图不存在，先运行 samples/make_samples.py 生成"), 404
    params = dict(DEFAULTS)
    params.update({"max_side": 1100, "spur_len": 14, "min_comp_px": 200,
                   "snap": 12, "max_nodes": 0})
    params.update(overrides)
    try:
        result = analyze_image(path, params)
    except Exception as exc:
        return jsonify(ok=False, error=f"示例识别失败：{exc}"), 400
    token = _register(result)
    return _payload(token, result, with_nodes=_want_auto_nodes(), demo=name)


@app.post("/api/analyze")
def api_analyze():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(ok=False, error="没有收到图片文件"), 400
    try:
        result = analyze_image(file.stream, _analyze_params(request.form))
    except Exception as exc:                        # 识别失败的原因要透给前端
        return jsonify(ok=False, error=f"识别失败：{exc}"), 400
    if not result["meta"].get("skeleton_px"):
        return jsonify(ok=False, error="没有识别到道路：换一张更清晰的图，或手动指定图像类型"), 400
    token = _register(result)
    hint = _coverage_hint(result["nodes"], result["meta"])
    return _payload(token, result, with_nodes=_want_auto_nodes(), hint=hint)


@app.post("/api/nodes")
def api_nodes():
    """
    用户点选路口 → 路网。

    前端只把"点了哪些位置"传上来，真正连哪条路由后端在骨架上算：
    每个点吸附到最近的骨架上，再沿骨架做多源 BFS，两个点碰头处就切成一条路段。
    这样点几个点就有几个路口，路段永远沿着识别出来的路走。
    """
    data = request.get_json(silent=True) or {}
    token = data.get("token")
    if token not in STORE:
        return jsonify(ok=False, error="会话已过期，请重新识别路网"), 400
    g = STORE[token]
    skel = g.get("skel")
    if not skel:
        return jsonify(ok=False, error="这张图没有骨架数据，请重新识别一次"), 400

    raw = data.get("points") or []
    pts = []
    for p in raw:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                pts.append([float(p[0]), float(p[1])])
            except (TypeError, ValueError):
                continue
    tol = max(2.0, min(60.0, float(data.get("tol") or 16.0)))

    w, h = int(skel["w"]), int(skel["h"])
    bits = np.unpackbits(np.frombuffer(base64.b64decode(skel["bits"]), dtype=np.uint8))
    arr = bits[: w * h].reshape(h, w).astype(bool)

    res = pixelgraph.build(arr, pts, tol, (skel.get("ox") or 0, skel.get("oy") or 0))
    adj = gmod.build_adj(len(res["nodes"]), res["edges"])
    g["nodes"] = res["nodes"]
    g["edges"] = res["edges"]
    g["adj"] = adj
    g["diag"] = gmod.diagnose(len(res["nodes"]), adj)
    g["points"] = pts

    return jsonify(ok=True, token=token, nodes=res["nodes"], edges=res["edges"],
                   diag=g["diag"], snapped=res["snapped"], dropped=res["dropped"],
                   points=pts)


@app.post("/api/solve")
def api_solve():
    data = request.get_json(silent=True) or {}
    token = data.get("token")
    if token not in STORE:
        return jsonify(ok=False, error="会话已过期，请重新识别路网"), 400
    g = STORE[token]
    want = str(data.get("want") or "auto").lower()
    mode = str(data.get("mode") or "auto").lower()
    limit = max(0.2, min(30.0, float(data.get("time_limit") or 5.0)))
    start = data.get("start")
    start = int(start) if isinstance(start, (int, float)) and 0 <= int(start) < len(g["nodes"]) else None

    if data.get("all"):
        # 全部解：把能走出来的回路/路径都列出来（有上限，避免密集路网上搜爆）
        want_all = "cycle" if want in ("cycle", "auto") else "path"
        cap = max(1, min(400, int(data.get("limit") or 60)))
        solver = hamilton.HamiltonSolver(len(g["nodes"]), g["adj"])
        got = solver.all_solutions(closed=(want_all == "cycle"), limit=cap,
                                   time_limit=limit, start=start)
        sols = []
        for i, od in enumerate(got["solutions"]):
            closed_i = bool(want_all == "cycle")
            sols.append({
                "i": i,
                "order": od,
                "closed": closed_i,
                "geometry": _route_geometry(g, od, closed_i),
                "invalid": _verify_order(g, od, closed_i) if od else None,
            })
        res = {
            "all": True, "kind": want_all, "closed": bool(want_all == "cycle"),
            "count": len(sols), "capped": got["capped"], "timed_out": got["timed_out"],
            "complete": got["complete"], "solutions": sols,
            "mode": "exact", "proven": got["complete"], "elapsed": 0.0,
            "expansions": solver.expansions, "diag": g["diag"], "order": [],
        }
        res["message"] = (
            (f"共找到 {len(sols)} 条{('回路' if want_all == 'cycle' else '路径')}"
             + ("（已达上限，可能还有更多）" if got["capped"] else
                ("（时间到，可能还有更多）" if got["timed_out"] else "（已穷尽，就这些）")))
            if sols else
            ("已穷尽搜索：该路网不存在汉密尔顿" + ("回路" if want_all == "cycle" else "路径")))
        return jsonify(ok=True, result=res)

    res = hamilton.solve(len(g["nodes"]), g["adj"], want=want, mode=mode,
                         time_limit=limit, seed=int(data.get("seed") or 0), start=start)
    order = res.get("order") or []
    bad = _verify_order(g, order, bool(res.get("closed"))) if order else None
    if bad:
        res["invalid"] = bad
    res["geometry"] = _route_geometry(g, order, res.get("closed"))
    res["diag"] = g["diag"]
    return jsonify(ok=True, result=res)


def _verify_order(g: dict, order: list, closed: bool) -> str | None:
    """
    校验求解器给回的结点序列真的是"一条汉密尔顿路径"：
      · 每个路口恰好出现一次（不重复 = 不会重复走边）
      · 相邻两个路口之间确实有路段
    返回 None 表示通过；否则返回人类可读的原因。
    """
    n = len(g["nodes"])
    if len(set(order)) != len(order):
        dup = [v for v in set(order) if order.count(v) > 1]
        return f"结果里路口重复出现：{dup[:5]}"
    if len(order) != n:
        return f"结果只经过 {len(order)}/{n} 个路口，不是完整路径"
    pairs = set()
    for e in g["edges"]:
        pairs.add((e["u"], e["v"]))
        pairs.add((e["v"], e["u"]))
    for i in range(len(order) - 1):
        if (order[i], order[i + 1]) not in pairs:
            return f"相邻路口 {order[i]} → {order[i + 1]} 之间没有路段"
    if closed and len(order) > 2 and (order[-1], order[0]) not in pairs:
        return f"回路缺口：{order[-1]} → {order[0]} 之间没有路段"
    return None


def _route_geometry(g: dict, order: list, closed: bool):
    """
    结点序列 → 沿着真实道路走的折线（不是简单把点连起来）。

    两个坑：
      · 同一对路口之间可能有好几条路段（两条路绕成一个环，两端却接在同一对路口上）。
        以前用 {(u,v): pts} 存，后写的把先写的覆盖掉，于是路线永远画在"最后一条"上，
        看起来就像走了同一条边两遍、或者拐错了弯。改成按 pair 存列表，画的时候挑
        接得上的那一条。
      · 万一 pair 找不到（理论上不该有），以前直接用两点直线兜底，那会凭空画出一条
        穿街区的假路。现在改成跳过这一段，并在返回值里报出来。
    """
    if not order:
        return {"points": [], "stops": [], "missing": 0, "parallel": 0}
    edge_map: dict[tuple, list] = {}
    for e in g["edges"]:
        edge_map.setdefault((e["u"], e["v"]), []).append(e["pts"])
        edge_map.setdefault((e["v"], e["u"]), []).append(list(reversed(e["pts"])))
    parallel = sum(1 for k in edge_map if len(edge_map[k]) > 1 and k[0] < k[1])

    seq = list(order) + ([order[0]] if closed and len(order) > 1 else [])
    points = []
    missing = 0
    for i in range(len(seq) - 1):
        cands = edge_map.get((seq[i], seq[i + 1])) or []
        if not cands:
            missing += 1
            continue
        if len(cands) > 1 and points:
            # 多条平行路段：挑起点离上一段末尾最近的那条，保证画面是连续的
            lx, ly = points[-1]
            cands = sorted(cands, key=lambda q: (q[0][0] - lx) ** 2 + (q[0][1] - ly) ** 2)
        pts = cands[0]
        points.extend(pts[1:] if points else pts)
    stops = [{"id": v, "x": g["nodes"][v]["x"], "y": g["nodes"][v]["y"]} for v in seq]
    return {"points": points, "stops": stops, "missing": missing, "parallel": parallel}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f" * 城市路网汉密尔顿  v2  ->  http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
