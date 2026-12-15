"""Play one episode with a trained Pac-Man PPO checkpoint."""

import argparse
import io
import shutil
import time
from pathlib import Path

import torch

from pacman_wam.envs import PacmanEnv
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.ppo.models import ActorCritic, prediction_horizon
from pacman_wam.ppo.obs import NUM_ACTIONS, encode_obs


class GifBoard:
    """Draw Berkeley-style maze contours once, then overlay the live game state."""

    cell = 32  # Draw at double resolution for smooth contours in the GIF.

    def xy(self, x, y):
        return (round((x + 1) * self.cell), round((self.height - y) * self.cell))

    def __init__(self, walls):
        from PIL import Image, ImageChops, ImageDraw, ImageFilter

        self.height, width = walls.shape
        self.size = ((width + 1) * self.cell, (self.height + 2) * self.cell)
        solid = Image.new("L", self.size)
        draw = ImageDraw.Draw(solid)
        cells = {(x, y) for y, x in walls.bool().nonzero().tolist()}
        radius = round(self.cell * 0.15)
        for x, y in cells:
            cx, cy = self.xy(x, y)
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), fill=255)
            for neighbor in ((x+1, y), (x, y+1)):
                if neighbor in cells:
                    draw.line(((cx, cy), self.xy(*neighbor)), fill=255, width=2*radius+1)
            if {(x+1, y), (x, y+1), (x+1, y+1)} <= cells:
                draw.rectangle((cx, cy-self.cell, cx+self.cell, cy), fill=255)
        outline = ImageChops.subtract(solid, solid.filter(ImageFilter.MinFilter(5)))
        self.background = Image.new("RGB", self.size, "black")
        self.background.paste("#245aff", mask=outline)

    def frame(self, obs, score):
        from PIL import Image, ImageDraw, ImageFont

        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        def disk(x, y, radius, color):
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)

        for plane, radius in ((1, 3), (2, 8)):
            for y, x in obs["map"][0, plane].nonzero().tolist():
                disk(*self.xy(x, y), radius, "#faf6ee")
        directions = obs["directions"][0].tolist()
        timers = obs["scared_timers"][0].tolist()
        colors = ("#ef433c", "#ffaece", "#54d9ed", "#ffae40")
        for i, (x, y) in enumerate(obs["positions"][0].tolist()):
            cx, cy = self.xy(x, y)
            heading = directions[i]
            if i == 0:
                angle = (0, 270, 90, 0, 180)[heading]
                draw.pieslice((cx-16, cy-16, cx+16, cy+16), angle+20, angle+340, fill="#ffff3d")
            else:
                color = "white" if timers[i-1] > 0 else colors[(i-1) % len(colors)]
                draw.pieslice((cx-15, cy-16, cx+15, cy+12), 180, 360, fill=color)
                draw.polygon([(cx-15, cy-2), (cx+15, cy-2), (cx+15, cy+14),
                              (cx+9, cy+9), (cx+4, cy+14), (cx, cy+9),
                              (cx-6, cy+14), (cx-10, cy+9), (cx-15, cy+14)], fill=color)
                dx, dy = ((0,0), (0,-2), (0,2), (2,0), (-2,0))[heading]
                for offset in (-6, 6):
                    disk(cx+offset, cy-3, 5, "white")
                    disk(cx+offset+dx, cy-3+dy, 2, "#18223c")
        draw.text((self.cell, self.size[1]-self.cell*1.3), f"SCORE:  {score:g}",
                  fill="#ffff60", font=ImageFont.load_default(size=20))
        return image.resize((self.size[0]//2, self.size[1]//2),
                            Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE)


def berkeley_frame():
    """Export the Tk canvas drawn by env.render(), including its score panel."""
    from PIL import Image
    from graphicsUtils import _canvas

    width, height = _canvas.winfo_width(), _canvas.winfo_height()
    postscript = _canvas.postscript(x=0, y=0, width=width, height=height,
                                    pagewidth=f"{width}p", colormode="color")
    with Image.open(io.BytesIO(postscript.encode("utf-8"))) as image:
        return image.convert("P", palette=Image.Palette.ADAPTIVE)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample", action="store_true", help="sample actions instead of taking argmax")
    parser.add_argument("--headless", action="store_true", help="skip the Tk window")
    parser.add_argument("--max-steps", type=int)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--gif", type=Path, help="save an animated episode without opening a window")
    output.add_argument("--window-gif", type=Path, help="record the native Tk canvas after each move")
    parser.add_argument("--env", choices=["wam", "berkeley"], default="wam")
    args = parser.parse_args()

    if args.window_gif and (args.headless or not shutil.which("gs")):
        parser.error("--window-gif requires a display and Ghostscript (gs)")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["args"]
    limit = config["max_episode_steps"] if args.max_steps is None else args.max_steps
    if args.env == "berkeley":
        if args.device != "cpu":
            parser.error("Berkeley evaluation requires CPU and direct policy execution")
        env = BerkeleyEnv(max_episode_steps=limit)
    else:
        env = PacmanEnv(device=args.device, max_episode_steps=limit,
                    validate_actions=not config["no_action_mask"])
    try:
        obs = env.get_state()
        ghost_features = config.get("ghost_features", False)
        shape = encode_obs(obs, ghost_features).shape[1:]
        policy = ActorCritic(*shape, NUM_ACTIONS, upscale=config["upscale"],
                         future_horizon=prediction_horizon(config)).to(args.device)
        policy.load_state_dict(checkpoint["model"])
        policy.eval()
        obs, info = env.reset(seed=args.seed)
        board = GifBoard(obs["map"][0, 0]) if args.gif else None
        frames = [board.frame(obs, 0)] if board else []
        if not args.headless and not args.gif:
            env.render()
            if args.window_gif:
                frames.append(berkeley_frame())
        while True:
            mask = None if config["no_action_mask"] else info["action_mask"]
            action, _, _ = policy.act(encode_obs(obs, ghost_features), mask, deterministic=not args.sample)
            obs, _, terminated, truncated, info = env.step(action)
            if not args.headless and not args.gif:
                env.render()
                if args.window_gif:
                    frames.append(berkeley_frame())
                else:
                    time.sleep(0.1)
            if args.gif:
                frames.append(board.frame(obs, info["episode_return"].item()))
            if (terminated | truncated).item():
                break
        destination = args.window_gif or args.gif
        if destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(destination, save_all=True, append_images=frames[1:], duration=80, loop=0)
        print(f"checkpoint_step={checkpoint['global_step']} steps={info['episode_length'].item()} "
              f"return={info['episode_return'].item():g} terminated={terminated.item()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
