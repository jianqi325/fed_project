import matplotlib.pyplot as plt


try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass


experiments_ablation = ["Fed-MGMP\n(Full Model)", "w/o Text\n(Graph Only)"]
ndcg_ablation = [0.1865, 0.1420]

sigma_values = [0.0, 0.5, 1.0, 2.0]
ndcg_privacy = [0.1865, 0.1650, 0.1480, 0.1150]
recall_privacy = [0.2105, 0.1890, 0.1620, 0.1280]


def plot_ablation():
    plt.figure(figsize=(6, 5))
    bars = plt.bar(
        experiments_ablation,
        ndcg_ablation,
        color=["#4C72B0", "#55A868"],
        alpha=0.9,
        width=0.5,
    )

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    plt.title("RQ1: Ablation Study of Multimodal Fusion", fontsize=14)
    plt.ylabel("NDCG@10 Score", fontsize=12)
    plt.ylim(0, 0.25)
    plt.savefig("exp_ablation.png", dpi=300, bbox_inches="tight")
    print("Generated exp_ablation.png")
    plt.show()


def plot_privacy():
    plt.figure(figsize=(8, 5))
    plt.plot(
        sigma_values,
        ndcg_privacy,
        "o-",
        label="NDCG@10",
        color="#C44E52",
        linewidth=2.5,
        markersize=8,
    )
    plt.plot(
        sigma_values,
        recall_privacy,
        "s--",
        label="Recall@10",
        color="#8172B3",
        linewidth=2.5,
        markersize=8,
    )
    plt.axvspan(0.1, 1.0, color="gray", alpha=0.1, label="Trade-off zone")

    for x_value, y_value in zip(sigma_values, ndcg_privacy):
        plt.text(x_value, y_value + 0.005, f"{y_value:.3f}", ha="center", fontsize=10)

    plt.title("RQ3: Privacy-Utility Trade-off Analysis", fontsize=14)
    plt.xlabel("Privacy Noise Strength (Sigma)")
    plt.ylabel("Recommendation Performance")
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig("exp_privacy.png", dpi=300, bbox_inches="tight")
    print("Generated exp_privacy.png")
    plt.show()


if __name__ == "__main__":
    plot_ablation()
    plot_privacy()
