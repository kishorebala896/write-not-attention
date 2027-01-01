"""Run the selector comparison. Deterministic, takes a few seconds."""

from write_not_attention import run_budget_sweep


def show(title: str, results: dict) -> None:
    print(title)
    names = list(next(iter(results.values())).keys())
    header = "budget  " + "  ".join(f"{n:>22}" for n in names)
    print(header)
    for frac, row in results.items():
        cells = "  ".join(f"{row[n]:>22.3f}" for n in names)
        print(f"{frac:>5.0%}   {cells}")
    print()


def main() -> None:
    print("Evidence recall when compressing a 120-sentence document")
    print("(12 evidence sentences hidden among distractors, echoes, filler;")
    print(" 200 synthetic documents per number)\n")

    show("== default: heads write with mixed signs ==", run_budget_sweep())

    print("Ablation: what if every head writes with the same sign?")
    print("Then signed projection should stop cancelling itself out.\n")
    show("== sign_flip_prob = 0 ==", run_budget_sweep(sign_flip_prob=0.0))
    show("== sign_flip_prob = 0.25 ==", run_budget_sweep(sign_flip_prob=0.25))

    print("Ablation: what if distractors don't hog attention?")
    print("Attention-based selection should recover somewhat.\n")
    show(
        "== distractor_attention = 1.0 ==",
        run_budget_sweep(distractor_attention=1.0),
    )


if __name__ == "__main__":
    main()
