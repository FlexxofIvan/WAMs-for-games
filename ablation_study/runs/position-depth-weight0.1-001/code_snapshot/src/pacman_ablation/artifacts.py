"""Offline summaries and saved-state visualization."""
import csv
import json
from pathlib import Path
from .storage import publish


def summarize(run):
    records = [json.loads(p.read_text()) for p in sorted((run.output / "tasks").glob("*/episode.json"))]
    risks = [row for p in sorted((run.output / "risk_tasks").glob("*.json"))
             for row in json.loads(p.read_text())["rows"]]
    output = run.output / "analysis"
    output.mkdir(exist_ok=True)
    for name, rows in (("episodes", records), ("risk", risks)):
        if not rows:
            continue
        path = output / (name + ".csv")
        if path.exists():
            continue
        fields = sorted(set().union(*(row.keys() for row in rows)))
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if risks:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from collections import defaultdict
        values = defaultdict(list)
        for row in risks:
            values[row["source"], row["backend"], row["continuation"], row["horizon"]].append(row["risk"])
        fig, ax = plt.subplots()
        for source, backend, policy in sorted({key[:3] for key in values}):
            horizons = sorted(key[3] for key in values if key[:3] == (source, backend, policy))
            ax.plot(horizons, [sum(values[source, backend, policy, h])/len(values[source, backend, policy, h])
                               for h in horizons], label=f"{source}/{backend}/{policy}")
        ax.set(xlabel="Horizon (turns)", ylabel="Mean sampled death fraction",
               title="Exploratory root/action averages")
        ax.legend(fontsize=6)
        for suffix in ("png", "pdf", "svg"):
            path = output / ("risk_horizon." + suffix)
            if not path.exists():
                fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def mine(run):
    candidates = []
    for path in sorted((run.output / "tasks").glob("*/episode.json")):
        episode = json.loads(path.read_text())
        decisions = [json.loads(line) for line in (run.output / episode["trace_ref"]).read_text().splitlines()]
        start = 0
        for index, row in enumerate(decisions):
            if row["score_delta"] != -1:
                if index-start >= 10:
                    candidates.append(dict(task_id=episode["task_id"], seed=episode["seed"],
                                           start=start, end=index, kind="native_turn_cost_streak",
                                           interpretation="candidate nonprogress; event review required"))
                start = index+1
    path = run.output / "events.json"
    if not path.exists():
        publish(path, dict(candidates=candidates, ghost_hunting="unverified: capsule-wait and chase detector not implemented"))


def replay(run):
    """Render a bounded saved-state schematic GIF without regenerating game RNG."""
    import torch
    from PIL import Image, ImageDraw

    for path in sorted((run.output / "tasks").glob("*/episode.json"))[:2]:
        episode = json.loads(path.read_text())
        output = run.output / "clips" / (episode["task_id"] + ".gif")
        if output.exists():
            continue
        output.parent.mkdir(exist_ok=True)
        frames = []
        trace = (run.output / episode["trace_ref"]).read_text().splitlines()
        for line in trace[:120]:
            row = json.loads(line)
            state = torch.load(run.output / row["state_ref"], weights_only=True)
            maps = state["map"][0]
            height, width = maps.shape[-2:]
            scale = 12
            image = Image.new("RGB", (width*scale, height*scale+32), "black")
            draw = ImageDraw.Draw(image)
            for y in range(height):
                for x in range(width):
                    if maps[0, y, x]:
                        draw.rectangle((x*scale, y*scale, (x+1)*scale-1, (y+1)*scale-1), fill="navy")
                    elif maps[1, y, x]:
                        draw.ellipse((x*scale+5, y*scale+5, x*scale+7, y*scale+7), fill="white")
            for index, position in enumerate(state["positions"][0]):
                x, y = map(float, position)
                draw.ellipse((x*scale, y*scale, x*scale+9, y*scale+9),
                             fill="yellow" if index == 0 else "red")
            draw.text((2, height*scale), f"Saved replay turn {row['turn']} score {row['score']}", fill="white")
            frames.append(image)
        if frames:
            frames[0].save(output, save_all=True, append_images=frames[1:], duration=100, loop=0)
