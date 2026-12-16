"""Play Berkeley Pacman using the trained diffusion policy (optional Tk display)."""

import argparse
import json
import time
from pathlib import Path

import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import DiffusionController, Maze, NoMaDPacman
from pacman_wam.nomad_v2 import DiffusionControllerV2, NoMaDPacmanV2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    candidates = [Path("artifacts/nomad_v3/best.pt"), Path("artifacts/nomad_v2/best.pt"),
                  Path("artifacts/nomad/policy.pt")]
    default_checkpoint = next((path for path in candidates if path.exists()), candidates[-1])
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--render", action="store_true", help="Requires Tkinter and a display")
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--trace", type=Path, help="Write actions and observed agent positions as JSON")
    args = parser.parse_args()
    if args.samples < 1 or args.max_steps < 1 or args.threads < 1 or args.delay < 0:
        parser.error("Expected positive samples, max-steps, threads and nonnegative delay")
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    v2 = checkpoint.get("format") == "nomad-pacman-v2"
    model_class = NoMaDPacmanV2 if v2 else NoMaDPacman
    model = model_class(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    trace = []
    try:
        state, info = env.reset(seed=args.seed)
        maze = Maze(state["map"][0, 0])
        controller_class = DiffusionControllerV2 if v2 else DiffusionController
        controller = controller_class(model, maze, args.seed + 1000000, args.samples, args.masked)
        if args.render:
            env.render()
        for step in range(args.max_steps):
            action = controller.act(state, info["action_mask"])
            before = state["positions"][0].tolist()
            state, reward, done, truncated, info = env.step(torch.tensor([action]))
            trace.append(dict(step=step, action=action, positions=before,
                              next_positions=state["positions"][0].tolist(), reward=float(reward.item())))
            if args.render:
                env.render()
                time.sleep(args.delay)
            if (done | truncated).item():
                break
        food = int(state["map"][0, 1].sum())
        result = dict(seed=args.seed, masked=args.masked, checkpoint=str(args.checkpoint),
                      policy_format="v2" if v2 else "v1", stop_actions=sum(t["action"] == 0 for t in trace),
                      steps=int(info["episode_length"].item()),
                      score=float(info["episode_return"].item()), food_remaining=food,
                      win=bool(done.item() and food == 0), death=bool(done.item() and food > 0),
                      truncated=bool(truncated.item()))
        print(json.dumps(result, indent=2))
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            args.trace.write_text(json.dumps(dict(result=result, trace=trace), indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
