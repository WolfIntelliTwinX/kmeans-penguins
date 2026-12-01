"""Regenerate every figure used in the README (takes about 30 seconds).

    python -m src.make_all
"""
import matplotlib

matplotlib.use("Agg")   # write files only, no windows

from . import animate, demo_init, elbow, interactive, label_switching  # noqa: E402

if __name__ == "__main__":
    print("1/5 Elbow method");          elbow.main([])
    print("2/5 k-means++ demo");        demo_init.main([])
    print("3/5 Main animation");        animate.main([])
    print("4/5 Label switching");       label_switching.main([])
    print("5/5 Local optimum example")
    interactive.main(["--points", "36,18;35,17;47,18", "--save", str(animate.ASSETS / "local_optimum.gif")])
    print("Done – everything is in assets/")
