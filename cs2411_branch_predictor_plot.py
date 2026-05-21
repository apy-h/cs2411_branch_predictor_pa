import pandas as pd
import matplotlib.pyplot as plt

# /mnt/c/Users/aarna/Downloads/cs2411/.venv/Scripts/python.exe cs2411_branch_predictor_plot.py

INPUT_FILE = "cs2411_branch_predictor_sweep.csv"

df = pd.read_csv(INPUT_FILE)

# Compute accuracy
df["accuracy"] = (df["count_correct"] / df["count_seen"]) * 100
df["accuracy"] = df["accuracy"].round(2)

plt.rcParams["figure.figsize"] = (8,5)


def plot_two_benchmarks(data, xcol, title, xlabel, filename):
    plt.figure()

    for bench in data["benchmark"].unique():
        subset = data[data["benchmark"] == bench].sort_values(xcol)

        plt.plot(
            subset[xcol],
            subset["accuracy"],
            marker="o",
            label=bench
        )

    plt.xscale("log", base=2)
    plt.xlabel(xlabel)
    plt.ylabel("Prediction Accuracy (%)")
    plt.title(title)
    plt.legend(title="Benchmark")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


############################################################
# GRAPH 1
# 1-bit local predictor vs BPB size
############################################################

plot_two_benchmarks(
    df[(df["predictor"]=="1bit") & (df["sweep_type"]=="BPB")],
    "swept_entries",
    "1-bit Local Branch Predictor Accuracy vs BPB Size",
    "BPB Size (Entries)",
    "plot_1bit_bpb.png"
)


############################################################
# GRAPH 2
# 2-bit local predictor vs BPB size
############################################################

plot_two_benchmarks(
    df[(df["predictor"]=="2bit") & (df["sweep_type"]=="BPB")],
    "swept_entries",
    "2-bit Local Branch Predictor Accuracy vs BPB Size",
    "BPB Size (Entries)",
    "plot_2bit_bpb.png"
)


############################################################
# GRAPH 3
# 2-level predictor sweeping HHRT
############################################################

plot_two_benchmarks(
    df[(df["predictor"]=="2level") & (df["sweep_type"]=="HHRT")],
    "hhrt_entries",
    "2-Level Predictor Accuracy vs HHRT Entries",
    "HHRT Entries",
    "plot_2level_hhrt.png"
)


############################################################
# GRAPH 4
# 2-level predictor sweeping PHT
############################################################

plot_two_benchmarks(
    df[(df["predictor"]=="2level") & (df["sweep_type"]=="PHT")],
    "pht_entries",
    "PHT Entries",
    "PHT Entries",
    "plot_2level_pht.png"
)


############################################################
# GRAPH 5
# Quantum benchmark comparison
############################################################

plt.figure()

quantum = df[df["benchmark"] == "quantum"]

# 1-bit
subset = quantum[(quantum["predictor"]=="1bit") & (quantum["sweep_type"]=="BPB")].sort_values("swept_entries")
plt.plot(subset["swept_entries"], subset["accuracy"], marker="o", label="1-bit Local (BPB size)")

# 2-bit
subset = quantum[(quantum["predictor"]=="2bit") & (quantum["sweep_type"]=="BPB")].sort_values("swept_entries")
plt.plot(subset["swept_entries"], subset["accuracy"], marker="o", label="2-bit Local (BPB size)")

# 2-level HHRT sweep with PHT=512
subset = quantum[(quantum["predictor"]=="2level") &
                 (quantum["sweep_type"]=="HHRT") &
                 (quantum["pht_entries"]==512)].sort_values("hhrt_entries")
plt.plot(subset["hhrt_entries"], subset["accuracy"], marker="o", label="2-Level (Sweep HHRT, PHT=512)")

# 2-level PHT sweep with HHRT=512
subset = quantum[(quantum["predictor"]=="2level") &
                 (quantum["sweep_type"]=="PHT") &
                 (quantum["hhrt_entries"]==512)].sort_values("pht_entries")
plt.plot(subset["pht_entries"], subset["accuracy"], marker="o", label="2-Level (Sweep PHT, HHRT=512)")

# LIKWID baseline (1 - 0.0007) converted to percentage
plt.axhline(y=(1 - 0.0007) * 100, color="black", linestyle=":", linewidth=1.5, label="likwid")

plt.xscale("log", base=2)
plt.xlabel("Entries (see legend for structure)")
plt.ylabel("Prediction Accuracy (%)")
plt.title("Branch Predictor Comparison on libquantum Benchmark")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("plot_quantum_comparison.png")
plt.close()


############################################################
# GRAPH 6
# dealII benchmark comparison
############################################################

plt.figure()

deal = df[df["benchmark"] == "dealII"]

# 1-bit
subset = deal[(deal["predictor"]=="1bit") & (deal["sweep_type"]=="BPB")].sort_values("swept_entries")
plt.plot(subset["swept_entries"], subset["accuracy"], marker="o", label="1-bit Local (BPB size)")

# 2-bit
subset = deal[(deal["predictor"]=="2bit") & (deal["sweep_type"]=="BPB")].sort_values("swept_entries")
plt.plot(subset["swept_entries"], subset["accuracy"], marker="o", label="2-bit Local (BPB size)")

# 2-level HHRT sweep
subset = deal[(deal["predictor"]=="2level") &
              (deal["sweep_type"]=="HHRT") &
              (deal["pht_entries"]==512)].sort_values("hhrt_entries")
plt.plot(subset["hhrt_entries"], subset["accuracy"], marker="o", label="2-Level (Sweep HHRT, PHT=512)")

# 2-level PHT sweep
subset = deal[(deal["predictor"]=="2level") &
              (deal["sweep_type"]=="PHT") &
              (deal["hhrt_entries"]==512)].sort_values("pht_entries")
plt.plot(subset["pht_entries"], subset["accuracy"], marker="o", label="2-Level (Sweep PHT, HHRT=512)")

# LIKWID baseline (1 - 0.0016) converted to percentage
plt.axhline(y=(1 - 0.0016) * 100, color="black", linestyle=":", linewidth=1.5, label="likwid")

plt.xscale("log", base=2)
plt.xlabel("Entries (see legend for structure)")
plt.ylabel("Prediction Accuracy (%)")
plt.title("Branch Predictor Comparison on dealII Benchmark")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("plot_dealII_comparison.png")
plt.close()


print("All plots generated successfully.")