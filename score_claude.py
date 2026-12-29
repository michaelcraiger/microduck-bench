"""Score only Claude's versions and the soccer program (PPO may still be training)."""
import curves
if __name__ == "__main__":
    every = curves.specs
    curves.specs = lambda: [s for s in every() if not s.startswith("ppo:")]
    curves.score(4)
