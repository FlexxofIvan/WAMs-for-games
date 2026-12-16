"""User-driven WAM simulation; there is no timed transition loop."""

import argparse

import torch
from pacman_wam.data.pacman.action import PacmanAction
from pacman_wam.envs.pacman import PacmanEnv


KEY_ACTIONS = {
    "Up": PacmanAction.NORTH,
    "Down": PacmanAction.SOUTH,
    "Right": PacmanAction.EAST,
    "Left": PacmanAction.WEST,
    "space": PacmanAction.STOP,
}


class ManualSession:
    """Advance one WAM round for each legal user action, until done."""

    def __init__(self, env, seed):
        self.env = env
        _, self.info = env.reset(seed=seed)
        self.done = False
        self.message = "Ready"

    def act(self, key):
        action = KEY_ACTIONS.get(key)
        if action is None or self.done:
            return False
        if not self.info["action_mask"][0, action].item():
            self.message = f"{action.name}: blocked"
            return False

        _, reward, terminated, truncated, self.info = self.env.step(int(action))
        self.done = bool((terminated | truncated).item())
        self.message = f"{action.name}: reward {reward.item():g}"
        if terminated.item():
            self.message += " | Episode ended"
        elif truncated.item():
            self.message += " | Step limit reached"
        return True


def play(seed=42, max_steps=1000):
    """Reuse Berkeley graphics to display WAM state and receive discrete keys."""
    env = PacmanEnv(num_envs=1, device="cpu", backend="eager",
                    max_episode_steps=max_steps)
    try:
        session = ManualSession(env, seed)
        env.render()
        import graphicsUtils

        window = graphicsUtils._root_window
        held = set()
        releases = {}

        def title():
            score = session.info["episode_return"].item()
            steps = session.info["episode_length"].item()
            window.title(f"WAM | Score {score:g} | Turn {steps} | {session.message}"
                         " | Arrows: move, Space: wait, Esc: quit")

        def press(event):
            key = event.keysym
            if key == "Escape":
                window.quit()
                return "break"
            if key in releases:
                window.after_cancel(releases.pop(key))
            if key in held:
                return "break"
            held.add(key)
            if session.act(key):
                env.render()
            title()
            return "break"

        def release(event):
            key = event.keysym
            # X11 autorepeat emits release/press pairs. Deferring the release
            # lets the repeated press cancel it without advancing another turn.
            releases[key] = window.after_idle(lambda: forget(key))
            return "break"

        def forget(key):
            releases.pop(key, None)
            held.discard(key)

        def clear(event):
            for callback in releases.values():
                window.after_cancel(callback)
            releases.clear()
            held.clear()

        window.bind("<KeyPress>", press)
        window.bind("<KeyRelease>", release)
        window.bind("<FocusOut>", clear)
        window.protocol("WM_DELETE_WINDOW", window.quit)
        title()
        window.mainloop()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Play directly inside the WAM, one keypress per round.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    play(args.seed, args.max_steps)
