# -*- coding: utf-8 -*-
"""
命令行版：不启动网页也能跑识别 + 求解，方便写实验报告时批量出结果。

  python cli.py 图片路径 [--type auto|line|tile|white|color] [--want cycle|path]
                          [--mode auto|exact|heuristic] [--out 输出图.png]
"""
from __future__ import annotations

import argparse

from core import DEFAULTS, analyze_image, graph as gmod, hamilton


def main():
    ap = argparse.ArgumentParser(description="城市路网识别 + 汉密尔顿路径")
    ap.add_argument("image", help="图片路径")
    ap.add_argument("--type", default="auto", choices=["auto", "line", "tile", "white", "color"])
    ap.add_argument("--want", default="auto", choices=["auto", "cycle", "path"])
    ap.add_argument("--mode", default="auto", choices=["auto", "exact", "heuristic"])
    ap.add_argument("--max-nodes", type=int, default=0)
    ap.add_argument("--short-edge", type=float, default=0)
    ap.add_argument("--border-trim", type=float, default=0)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--start", type=int, default=None, help="指定起点路口编号（默认由求解器挑）")
    ap.add_argument("--out", default="", help="把识别结果画到这张图上（留空则不输出）")
    args = ap.parse_args()

    p = dict(DEFAULTS)
    p.update({"image_type": args.type, "max_nodes": args.max_nodes,
              "short_edge": args.short_edge, "border_trim": args.border_trim})
    res = analyze_image(args.image, p)

    n = len(res["nodes"])
    adj = gmod.build_adj(n, res["edges"])
    diag = gmod.diagnose(n, adj)

    used = res["meta"].get("image_type_used") or args.type
    print(f"识别算法    : {used}")
    print(f"路口 / 路段 : {n} / {len(res['edges'])}")
    print(f"连通块      : {diag['component_count']}（最大 {diag['largest_component']}）")
    print(f"割点 / 度1  : {diag['articulation_count']} / {diag['degree_one']}")
    print(f"回路可能    : {diag['cycle_possible']}  {diag['cycle_reason']}")
    print(f"路径可能    : {diag['path_possible']}  {diag['path_reason']}")

    sol = hamilton.solve(n, adj, want=args.want, mode=args.mode, time_limit=args.time,
                         start=args.start)
    print(f"求解        : {sol['kind']}  覆盖 {sol['coverage']}/{n}  "
          f"{sol['elapsed']:.2f}s  {sol['message']}")
    if sol.get("order"):
        print("顺序        : " + " → ".join(str(v) for v in sol["order"]))

    if args.out:
        _draw(args.image, res, sol, args.out)
        print(f"结果图      : {args.out}")


def _draw(image_path: str, res: dict, sol: dict, out: str):
    """把识别出的路网和求解路线叠在原图上"""
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    w, h = res["meta"]["width"], res["meta"]["height"]
    if img.size != (w, h):
        img = img.resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    for e in res["edges"]:
        d.line([tuple(q) for q in e["pts"]], fill=(56, 189, 248), width=2)
    for nd in res["nodes"]:
        r = 3
        d.ellipse([nd["x"] - r, nd["y"] - r, nd["x"] + r, nd["y"] + r],
                  fill=(244, 63, 94) if nd["deg"] == 1 else (56, 189, 248))
    order = sol.get("order") or []
    if order:
        seq = order + ([order[0]] if sol.get("closed") else [])
        pts = [[res["nodes"][v]["x"], res["nodes"][v]["y"]] for v in seq]
        d.line([tuple(q) for q in pts], fill=(34, 197, 94), width=3)
    img.save(out)


if __name__ == "__main__":
    main()
