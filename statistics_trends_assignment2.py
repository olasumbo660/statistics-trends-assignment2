"""
Statistics and Trends Assignment 

What I saved in this file:
- Loads and preprocesses the dataset
- To creates three plots:
  1) Relational (scatter): reading score vs writing score
  2) Categorical (bar): average math score by gender
  3) Statistical (heatmap): correlation matrix of numeric columns
- Computes the 4 main statistical moments for a chosen column:
  mean, standard deviation, skewness, excess kurtosis
- Prints an interpretation of skewness and kurtosis


"""

from corner import corner  # Imported by template; not required but allowed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as ss
import seaborn as sns


def plot_relational_plot(df):
    """
    Create and save a relational (XY) plot.

   I used a scatter plot to show the relationship between reading score
    and writing score.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    x = df["reading score"]
    y = df["writing score"]

    ax.scatter(x, y, alpha=0.6)
    ax.set_title("Relational Plot: Reading vs Writing Scores")
    ax.set_xlabel("Reading Score")
    ax.set_ylabel("Writing Score")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # Optional: simple trend line (least squares)
    m, b = np.polyfit(x, y, 1)
    ax.plot(x, m * x + b)

    fig.tight_layout()
    plt.savefig("relational_plot.png", dpi=200)
    plt.close(fig)
    return


def plot_categorical_plot(df):
    """
    Create and save a categorical plot.

    Uses a bar chart to compare average math score by gender.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    grouped = df.groupby("gender")["math score"].mean().sort_values()
    ax.bar(grouped.index.astype(str), grouped.values)

    ax.set_title("Categorical Plot: Average Math Score by Gender")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Average Math Score")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    plt.savefig("categorical_plot.png", dpi=200)
    plt.close(fig)
    return


def plot_statistical_plot(df):
    """
    Create and save a statistical plot.

    Uses a correlation heatmap for numeric columns (math/reading/writing).
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr(numeric_only=True)

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )
    ax.set_title("Statistical Plot: Correlation Heatmap (Numeric Columns)")

    fig.tight_layout()
    plt.savefig("statistical_plot.png", dpi=200)
    plt.close(fig)
    return


def statistical_analysis(df, col: str):
    """
    Compute the four main statistical moments for a given column:
    mean, standard deviation, skewness, and excess kurtosis.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset.
    col : str
        The column name to analyse (must be numeric).

    Returns
    -------
    tuple
        (mean, stddev, skew, excess_kurtosis)
    """
    series = pd.to_numeric(df[col], errors="coerce").dropna()

    mean = float(series.mean())
    stddev = float(series.std(ddof=1))
    skew = float(ss.skew(series, bias=False))
    # fisher=True gives "excess kurtosis" (kurtosis - 3)
    excess_kurtosis = float(ss.kurtosis(series, fisher=True, bias=False))

    return mean, stddev, skew, excess_kurtosis


def preprocessing(df):
    """
    Preprocess the dataset.

    - Prints quick inspection outputs (head/describe/corr)
    - Drops duplicate rows
    - Checks for missing values
    - Ensures score columns are numeric
    """
    print("First 5 rows:")
    print(df.head(), "\n")

    print("Describe (numeric):")
    print(df.select_dtypes(include=[np.number]).describe(), "\n")

    # Basic cleaning
    df = df.drop_duplicates()

    # Ensure score columns are numeric (safe conversion)
    for col in ["math score", "reading score", "writing score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print("Missing values by column:")
    print(df.isna().sum(), "\n")

    # Correlation quick view
    numeric_df = df.select_dtypes(include=[np.number])
    print("Correlation (numeric columns):")
    print(numeric_df.corr(numeric_only=True), "\n")

    return df


def writing(moments, col):
    """
    Print a short interpretation of the statistical moments.
    """
    print(f"For the attribute {col}:")
    print(
        f"Mean = {moments[0]:.2f}, "
        f"Standard Deviation = {moments[1]:.2f}, "
        f"Skewness = {moments[2]:.2f}, and "
        f"Excess Kurtosis = {moments[3]:.2f}."
    )

    skew_val = moments[2]
    kurt_val = moments[3]

    # Skewness interpretation (simple thresholds)
    if skew_val > 0.5:
        skew_text = "right skewed"
    elif skew_val < -0.5:
        skew_text = "left skewed"
    else:
        skew_text = "not skewed"

    # Kurtosis interpretation using excess kurtosis
    # ~0: mesokurtic, <0: platykurtic, >0: leptokurtic
    if kurt_val > 0.5:
        kurt_text = "leptokurtic"
    elif kurt_val < -0.5:
        kurt_text = "platykurtic"
    else:
        kurt_text = "mesokurtic"

    print(f"The data was {skew_text} and {kurt_text}.")
    return


def main():
    """
    Main entry point.

    Expects a local file named 'data.csv' in the same folder.
    """
    df = pd.read_csv("data.csv")
    df = preprocessing(df)

    # Choose a numeric column for moment analysis
    col = "math score"

    plot_relational_plot(df)
    plot_statistical_plot(df)
    plot_categorical_plot(df)

    moments = statistical_analysis(df, col)
    writing(moments, col)
    return


if __name__ == "__main__":
    main()